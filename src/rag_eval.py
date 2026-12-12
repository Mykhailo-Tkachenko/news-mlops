"""Evaluate retrieval and answers on eval/rag_questions.jsonl and log the run to MLflow.

    make rag-eval     one run with configs/llm.yaml as it is
    make rag-sweep    one run per value of one parameter (top_k = 1, 3, 5), then a table

Retrieval metrics: hit rate at 1/3/5/10 and MRR (relevant article among the nearest chunks).
Answer metric: share of answers an LLM judge marks CORRECT against the reference answer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import mlflow
import pandas as pd

import rag_index
from llm_common import (
    LLM,
    ROOT,
    file_hash,
    flat_params,
    index_id,
    load_config,
    prompt_text,
    run_tags,
    setup_mlflow,
)

HIT_KS = (1, 3, 5, 10)


def load_questions(cfg: dict) -> list[dict]:
    path = ROOT / cfg["eval"]["questions"]
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rank_of(relevant: set[str], article_ids: list[str]) -> int | None:
    """1-based rank of the first relevant article among distinct retrieved articles."""
    seen: list[str] = []
    for aid in article_ids:
        if aid not in seen:
            seen.append(aid)
    for position, aid in enumerate(seen, start=1):
        if aid in relevant:
            return position
    return None


def retrieval_metrics(ranks: list[int | None], top_k: int) -> dict:
    n = len(ranks)
    out = {f"hit_rate_at_{k}": sum(r is not None and r <= k for r in ranks) / n for k in HIT_KS}
    out["hit_rate_at_top_k"] = sum(r is not None and r <= top_k for r in ranks) / n
    out["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    return out


def build_context(chunks: list[dict]) -> str:
    return "\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, start=1))


def cited_numbers(answer: str) -> list[int]:
    return [int(x) for x in re.findall(r"\[(\d+)\]", answer)]


STOPWORDS = set("""a an the and or but of to in on at for from by with as is are was were be been it its this that
these those he she they his her their him them we you i not no so than then there what which who whom how
why when where said says say also would could should will can about after before over into out up down more
most just only very""".split())


def key_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9$,.']+", text.lower().replace(",", "")) if w.strip(".'") not in STOPWORDS
            and len(w.strip(".'")) > 2}


def reference_recall(answer: str, reference: str) -> float:
    """Share of the reference's content words that appear in the answer. No LLM involved."""
    ref = {w.strip(".'") for w in key_words(reference)}
    ans = {w.strip(".'") for w in key_words(answer)}
    return len(ref & ans) / len(ref) if ref else 0.0


def judge_verdict(text: str) -> int:
    word = text.strip().upper()
    return 1 if word.startswith("CORRECT") else 0


def evaluate(cfg: dict, overrides: list[str], embedder, retrieval_only: bool = False) -> dict:
    tags = run_tags(cfg)
    idx = index_id(cfg, tags["data_hash"])
    conn = rag_index.connect()
    info = rag_index.index_info(conn, idx)
    if info is None:
        raise SystemExit(
            f"no index {idx} for this config (corpus, chunking, embedding model). Run `make index` "
            "with the same settings first; the evaluated index must be the one the config describes."
        )

    questions = load_questions(cfg)
    top_k, depth = cfg["retrieval"]["top_k"], max(cfg["retrieval"]["max_depth"], cfg["retrieval"]["top_k"])
    qvecs = embedder.queries([q["question"] for q in questions])

    llm = judge = None
    if not retrieval_only:
        llm, judge = LLM(cfg["llm"]), LLM(cfg["judge"])
        llm.check_model()
        answer_tmpl, judge_tmpl = prompt_text(cfg, "answer"), prompt_text(cfg, "judge")

    rows, ranks = [], []
    for q, vec in zip(questions, qvecs):
        hits = rag_index.search(conn, idx, vec, depth)
        rank = rank_of(set(q["relevant_article_ids"]), [h["article_id"] for h in hits])
        ranks.append(rank)
        row = {"id": q["id"], "question": q["question"], "rank": rank,
               "retrieved": " ".join(h["article_id"][:10] for h in hits[:top_k]),
               "reference": q["reference_answer"]}
        if llm is not None:
            context_chunks = hits[:top_k]
            answer = llm.complete(answer_tmpl.format(context=build_context(context_chunks), question=q["question"]))
            cites = cited_numbers(answer)
            verdict_text = judge.complete(judge_tmpl.format(question=q["question"], reference=q["reference_answer"],
                                                            answer=answer))
            row.update({"answer": answer, "cited": cites,
                        "cited_out_of_range": any(c < 1 or c > len(context_chunks) for c in cites),
                        "says_dont_know": "don't know" in answer.lower(),
                        "reference_recall": reference_recall(answer, q["reference_answer"]),
                        "judge_raw": verdict_text, "judge_correct": judge_verdict(verdict_text),
                        "human_correct": ""})
        rows.append(row)

    if llm is not None:
        # Judge control: every question again, with the reference answer of ANOTHER question as the
        # candidate. An honest judge says WRONG; the share of CORRECT is the judge's false positive rate.
        for i, row in enumerate(rows):
            wrong = rows[(i + len(rows) // 2) % len(rows)]["reference"]
            text = judge.complete(judge_tmpl.format(question=row["question"], reference=row["reference"],
                                                    answer=wrong))
            row["judge_control_correct"] = judge_verdict(text)
    conn.close()

    metrics = retrieval_metrics(ranks, top_k)
    if llm is not None:
        n = len(rows)
        metrics["answer_judge_accuracy"] = sum(r["judge_correct"] for r in rows) / n
        metrics["answer_reference_recall"] = sum(r["reference_recall"] for r in rows) / n
        metrics["judge_control_false_positive_rate"] = sum(r["judge_control_correct"] for r in rows) / n
        metrics["answer_dont_know_rate"] = sum(r["says_dont_know"] for r in rows) / n
        metrics["answer_cited_out_of_range_rate"] = sum(r["cited_out_of_range"] for r in rows) / n
        metrics.update(llm.stats.metrics("llm", cfg["llm"]["price_in_per_mtok"], cfg["llm"]["price_out_per_mtok"]))
        metrics.update(judge.stats.metrics("judge", cfg["llm"]["price_in_per_mtok"],
                                           cfg["llm"]["price_out_per_mtok"]))

    params = {
        **flat_params(cfg, ("retrieval", "chunking", "embedding", "corpus")),
        "llm.model": cfg["llm"]["model"], "llm.base_url": cfg["llm"]["base_url"],
        "llm.temperature": cfg["llm"]["temperature"], "llm.max_tokens": cfg["llm"]["max_tokens"],
        "llm.repetition_penalty": cfg["llm"].get("repetition_penalty", "server default"),
        "judge.repetition_penalty": cfg["judge"].get("repetition_penalty", "server default"),
        "judge.model": cfg["judge"]["model"],
        "prompt_answer_file": cfg["prompts"]["answer"], "prompt_answer_hash": file_hash(cfg["prompts"]["answer"]),
        "prompt_judge_file": cfg["prompts"]["judge"], "prompt_judge_hash": file_hash(cfg["prompts"]["judge"]),
        "eval_set_hash": file_hash(cfg["eval"]["questions"]), "eval_questions": len(questions),
        "index_id": idx, "index_docs": info["doc_count"], "index_chunks": info["chunk_count"],
        "overrides": ";".join(overrides) or "none", "retrieval_only": retrieval_only,
    }
    run_name = f"rag_top{top_k}_{cfg['embedding']['model'].split('/')[-1]}"
    mlflow.set_experiment(cfg["eval"]["experiment_rag"])
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({**tags, "component": "rag"})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        with tempfile.TemporaryDirectory() as tmp:
            per_q = Path(tmp) / "per_question.csv"
            pd.DataFrame(rows).to_csv(per_q, index=False)
            mlflow.log_artifact(str(per_q))
        for name in ("answer", "judge"):
            mlflow.log_artifact(str(ROOT / cfg["prompts"][name]), artifact_path="prompts")
        mlflow.log_artifact(str(ROOT / "configs" / "llm.yaml"), artifact_path="config")
    return {"run_id": run.info.run_id, "params": params, "metrics": metrics}


TABLE_HEAD = ("| varied | value | hit@1 | hit@3 | hit@5 | hit@10 | hit@top_k | MRR | judge accuracy "
              "| judge on wrong answers | reference recall | LLM p50 s | LLM p95 s | tokens in / out |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def table_row(name: str, value, m: dict) -> str:
    def f(key, fmt="{:.3f}"):
        return fmt.format(m[key]) if key in m else "-"

    tokens = f"{m['llm_tokens_in']} / {m['llm_tokens_out']}" if "llm_tokens_in" in m else "-"
    return (f"| {name} | {value} | {f('hit_rate_at_1')} | {f('hit_rate_at_3')} | {f('hit_rate_at_5')} "
            f"| {f('hit_rate_at_10')} | {f('hit_rate_at_top_k')} | {f('mrr')} | {f('answer_judge_accuracy')} "
            f"| {f('judge_control_false_positive_rate')} | {f('answer_reference_recall')} "
            f"| {f('llm_latency_p50_s', '{:.2f}')} | {f('llm_latency_p95_s', '{:.2f}')} | {tokens} |")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--sweep", metavar="KEY=V1,V2,V3", help="one run per value of one parameter")
    p.add_argument("--retrieval-only", action="store_true", help="skip the LLM, log retrieval metrics only")
    args = p.parse_args()
    setup_mlflow()

    base = load_config(args.overrides)
    embedder = rag_index.Embedder(base)  # the sweep varies retrieval settings, not the embedding model
    if args.sweep:
        key, values = args.sweep.split("=", 1)
        runs = [(v, args.overrides + [f"{key}={v}"]) for v in values.split(",")]
    else:
        key, runs = "config", [("as is", args.overrides)]

    print(TABLE_HEAD)
    for value, overrides in runs:
        cfg = load_config(overrides)
        if cfg["embedding"] != base["embedding"]:
            embedder = rag_index.Embedder(cfg)
        result = evaluate(cfg, overrides, embedder, args.retrieval_only)
        print(table_row(key, value, result["metrics"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
