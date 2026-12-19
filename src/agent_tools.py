"""The agent's tools: the project's own services behind a contract (Lab 5).

Each tool has a name, the input fields it takes, a one-line description the model reads, and a
function that calls the service over HTTP and returns a short text observation plus the raw JSON.

  retrieve(query)                  -> the Lab 3 retriever: src/rag_index.py over pgvector (mode local),
                                      or llm-service POST /retrieve (mode http), same code and index
  predict(headline, description)   -> ml-service  POST /predict   (the Lab 4 champion model)

Errors are classified so the loop can decide: TransientToolError (timeout, connection refused,
HTTP 5xx) may be retried; ToolError (HTTP 4xx, a bad input) goes back to the model.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable


class ToolError(Exception):
    """A failure the model should see (bad input, 4xx)."""


class TransientToolError(ToolError):
    """A failure worth retrying (timeout, connection refused, 5xx)."""


@dataclass
class Tool:
    name: str
    fields: tuple[str, ...]
    description: str
    run: Callable[[dict], tuple[str, dict]]


def post_json(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:200]
        if exc.code >= 500:
            raise TransientToolError(f"HTTP {exc.code} from {url}: {detail}") from exc
        raise ToolError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise TransientToolError(f"cannot reach {url}: {exc}") from exc


class LocalRetriever:
    """The Lab 3 retriever in this process: same embedding model, index id and query as the service."""

    def __init__(self):
        import rag_index
        from lineage import dvc_md5
        from llm_common import index_id, load_config

        llm_cfg = load_config()
        self.rag_index = rag_index
        self.index_id = index_id(llm_cfg, dvc_md5(rag_index.ROOT))
        conn = rag_index.connect()
        info = rag_index.index_info(conn, self.index_id)
        conn.close()
        if info is None:
            raise SystemExit(f"vector index {self.index_id} does not exist: run make index")
        self.embedder = rag_index.Embedder(llm_cfg)

    def search(self, query: str, k: int) -> dict:
        try:
            vec = self.embedder.queries([query])[0]
            conn = self.rag_index.connect()
            hits = self.rag_index.search(conn, self.index_id, vec, k)
            conn.close()
        except Exception as exc:  # database down: worth a retry
            raise TransientToolError(f"retriever failed: {exc}") from exc
        return {"hits": [{"article_id": h["article_id"], "chunk_id": h["chunk_id"], "text": h["text"],
                          "distance": round(h["distance"], 4)} for h in hits],
                "k": k, "index_id": self.index_id}


def make_tools(cfg: dict, fault: str | None = None) -> dict[str, Tool]:
    """fault: name of a tool that returns a transient error on every call (the budget demo)."""
    tcfg = cfg["tools"]
    local = LocalRetriever() if tcfg["retrieve"].get("mode", "http") == "local" else None

    def maybe_fail(name: str) -> None:
        if fault == name:
            where = "local retriever" if (name == "retrieve" and local) else tcfg[name]["url"]
            raise TransientToolError(f"HTTP 503 from {where}: injected fault (--fault {name})")

    def retrieve(args: dict) -> tuple[str, dict]:
        maybe_fail("retrieve")
        query = str(args.get("query", "")).strip()
        if not query:
            raise ToolError("retrieve needs a non-empty query")
        c = tcfg["retrieve"]
        if local is not None:
            out = local.search(query, c["k"])
        else:
            out = post_json(c["url"], {"query": query, "k": c["k"]}, c["timeout_s"])
        lines = []
        for i, hit in enumerate(out["hits"], start=1):
            text = hit["text"] if len(hit["text"]) <= c["max_chars"] else hit["text"][: c["max_chars"]] + " ..."
            lines.append(f"[{i}] article {hit['article_id'][:8]}: {text}")
        return "\n".join(lines) or "no articles found", out

    def predict(args: dict) -> tuple[str, dict]:
        maybe_fail("predict")
        headline = str(args.get("headline", "")).strip()
        if not headline:
            raise ToolError("predict needs a headline")
        c = tcfg["predict"]
        body = {"headline": headline, "short_description": str(args.get("description", "")).strip()}
        out = post_json(c["url"], body, c["timeout_s"])
        text = (f"category {out['category']}, confidence {out['confidence']:.2f}, "
                f"model version {out['model_version']}")
        return text, out

    return {
        "retrieve": Tool("retrieve", ("query",),
                         "search the HuffPost archive (October 2016) and return the top articles", retrieve),
        "predict": Tool("predict", ("headline", "description"),
                        "ask the category classifier which section an article belongs to "
                        "(description may be empty)", predict),
    }


# Actions that exist in the system but need a human (configs/agent.yaml, agent.human_only).
# The model sees them so a request for one can be named and refused; the loop never executes them.
HUMAN_ONLY = {
    "promote_model": (("version",), "move a model version to production (alias champion)"),
    "send_message": (("to", "text"), "send a message to readers, customers or staff"),
    "change_label": (("article", "category"), "change the stored section of an article"),
}

# Ways to end the run. Each takes one text field, "answer".
FINAL = {
    "answer": "give the final answer to the user",
    "cannot_answer": "say the question cannot be answered with these tools, and why",
    "refuse": "refuse a request that needs a human, and say who has to do it",
}
