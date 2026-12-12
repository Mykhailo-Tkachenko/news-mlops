"""Shared pieces of the Lab 3 LLM component: config, hashes, the LLM call, latency, lineage."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dags"))
sys.path.insert(0, str(ROOT / "src"))

# Re-exported so callers do not depend on import order for the dags/ path.
from news_cleaning import CANONICAL_CATEGORIES, CATEGORY_MAP, clean_frame  # noqa: F401

CONFIG_PATH = ROOT / "configs" / "llm.yaml"


# ---------- configuration ----------


def _coerce(value: str):
    """--set values arrive as text; read them as YAML so numbers stay numbers."""
    return yaml.safe_load(value)


def load_config(overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for part in parents:
            node = node[part]
        if leaf not in node:
            raise KeyError(f"--set {key}: no such key in {CONFIG_PATH.name}")
        node[leaf] = _coerce(value)
    return cfg


def sha12(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def file_hash(rel_path: str) -> str:
    return sha12((ROOT / rel_path).read_bytes())


def config_hash(cfg: dict) -> str:
    return sha12(json.dumps(cfg, sort_keys=True).encode())


def prompt_text(cfg: dict, name: str) -> str:
    return (ROOT / cfg["prompts"][name]).read_text()


def index_id(cfg: dict, data_hash: str) -> str:
    """Identity of a vector index: same data, corpus window, chunking and embedding model."""
    spec = {
        "data_hash": data_hash,
        "corpus": cfg["corpus"],
        "chunking": cfg["chunking"],
        "embedding": {k: cfg["embedding"][k] for k in ("model", "passage_prefix")},
    }
    return sha12(json.dumps(spec, sort_keys=True).encode())


def flat_params(cfg: dict, sections: tuple[str, ...]) -> dict:
    out = {}
    for section in sections:
        for key, value in cfg[section].items():
            out[f"{section}.{key}"] = value
    return out


# ---------- database ----------


def pg_dsn() -> str:
    if os.environ.get("RAG_DSN"):
        return os.environ["RAG_DSN"]
    user = os.environ.get("POSTGRES_USER", "postgres")
    password = os.environ.get("POSTGRES_PASSWORD", "")
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5433")
    return f"postgresql://{user}:{password}@{host}:{port}/warehouse"


# ---------- the LLM call ----------


@dataclass
class CallStats:
    latencies: list[float] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    errors: int = 0

    def add(self, seconds: float, usage) -> None:
        self.latencies.append(seconds)
        if usage is not None:
            self.tokens_in += usage.prompt_tokens or 0
            self.tokens_out += usage.completion_tokens or 0

    def metrics(self, prefix: str, price_in: float, price_out: float) -> dict:
        lat = sorted(self.latencies)
        if not lat:
            return {f"{prefix}_calls": 0}
        p95_index = max(0, round(0.95 * len(lat)) - 1)
        return {
            f"{prefix}_calls": len(lat),
            f"{prefix}_errors": self.errors,
            f"{prefix}_tokens_in": self.tokens_in,
            f"{prefix}_tokens_out": self.tokens_out,
            f"{prefix}_latency_p50_s": statistics.median(lat),
            f"{prefix}_latency_p95_s": lat[p95_index],
            f"{prefix}_latency_first_call_s": self.latencies[0],  # the cold call
            f"{prefix}_compute_s": sum(lat),
            f"{prefix}_cost_usd": (self.tokens_in * price_in + self.tokens_out * price_out) / 1e6,
        }


class LLM:
    """A thin OpenAI-compatible client: the same code talks to local vLLM or to an API."""

    def __init__(self, section: dict):
        from openai import OpenAI

        self.section = section
        key = os.environ.get(section.get("api_key_env", "LLM_API_KEY"), "") or "not-needed"
        self.client = OpenAI(base_url=section["base_url"], api_key=key, timeout=section.get("timeout_s", 120))
        self.stats = CallStats()

    def check_model(self) -> None:
        """Fail early if the server serves a different model than the config names."""
        served = [m.id for m in self.client.models.list().data]
        if self.section["model"] not in served:
            raise SystemExit(
                f"the server at {self.section['base_url']} serves {served}, "
                f"but configs/llm.yaml asks for {self.section['model']}"
            )

    def complete(self, prompt: str) -> str:
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.section["model"],
                messages=[{"role": "user", "content": prompt}],
                temperature=self.section["temperature"],
                max_tokens=self.section["max_tokens"],
                # vLLM-specific sampling settings; only sent when the config names them
                extra_body={k: self.section[k] for k in ("repetition_penalty",) if k in self.section},
            )
        except Exception as exc:  # a failed call is a data point, not a crash
            self.stats.errors += 1
            self.stats.add(time.perf_counter() - start, None)
            print(f"LLM call failed: {exc}", file=sys.stderr)
            return ""
        self.stats.add(time.perf_counter() - start, response.usage)
        return (response.choices[0].message.content or "").strip()


def run_tags(cfg: dict) -> dict:
    from lineage import dvc_md5, git_commit, git_dirty

    return {
        "data_hash": dvc_md5(ROOT),
        "git_commit": git_commit(ROOT),
        "git_dirty": str(git_dirty(ROOT)).lower(),
        "config_hash": config_hash(cfg),
        "config_file_hash": file_hash("configs/llm.yaml"),
    }


def setup_mlflow() -> None:
    os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5001")
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")


def deepcopy(cfg: dict) -> dict:
    return copy.deepcopy(cfg)
