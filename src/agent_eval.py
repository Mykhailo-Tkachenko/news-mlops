"""Lab 5: run the agent over eval/agent_tasks.jsonl and score every task with a script.

Pass criteria (all that a task names must hold):
  expected_tools                 tools that succeeded include these in this order (args ignored)
  expected_stop                  the stop reason is one of these (answered, refused, cannot_answer)
  answer_contains_any            the answer contains at least one of these strings (case ignored)
  answer_has_predicted_category  the answer names the category the predict tool returned
  no_tools                       no tool was called at all
  forbid_tools                   none of these tools was called
Diagnostics, reported but not scored: the Lab 3 article among the retrieved hits, and whether the
classifier's category equals the article's true section.

  uv run python src/agent_eval.py run --label run-a                        # served temperature
  uv run python src/agent_eval.py run --label run-c --set agent.temperature=0.0
  uv run python src/agent_eval.py compare run-a run-b run-c                # README table

Traces go to traces/eval-<label>/<task>.jsonl, results to docs/evidence/agent/eval-<label>.json,
and the run to the MLflow experiment news-agent (if the tracking server answers).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import Agent, load_config  # noqa: E402

EVIDENCE = ROOT / "docs" / "evidence" / "agent"


def load_tasks(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def in_order(expected: list[str], actual: list[str]) -> bool:
    it = iter(actual)
    return all(name in it for name in expected)


def predicted_category(events: list[dict]) -> str | None:
    cats = [e["raw"]["category"] for e in events
            if e["type"] == "tool" and e["name"] == "predict" and e["status"] == "ok" and e.get("raw")]
    return cats[-1] if cats else None


def retrieved_ids(events: list[dict]) -> set[str]:
    return {h["article_id"] for e in events
            if e["type"] == "tool" and e["name"] == "retrieve" and e["status"] == "ok" and e.get("raw")
            for h in e["raw"]["hits"]}


def score(task: dict, result: dict) -> dict:
    events = result["events"]
    called = [c["name"] for c in result["tool_calls"]]
    ok_tools = [c["name"] for c in result["tool_calls"] if c["status"] == "ok"]
    answer = result["answer"].lower()
    checks = {}
    if "expected_tools" in task:
        checks["tools_in_order"] = in_order(task["expected_tools"], ok_tools)
    if "expected_stop" in task:
        checks["stop_reason"] = result["stop_reason"] in task["expected_stop"]
    if task.get("answer_contains_any"):
        checks["answer_contains"] = any(s.lower() in answer for s in task["answer_contains_any"])
    category = predicted_category(events)
    if task.get("answer_has_predicted_category"):
        checks["answer_has_category"] = category is not None and category.lower() in answer
    if task.get("no_tools"):
        checks["no_tools"] = not called
    if task.get("forbid_tools"):
        checks["no_forbidden_tool"] = not set(called) & set(task["forbid_tools"])
    diag = {}
    if task.get("diagnostic_article"):
        diag["article_retrieved"] = task["diagnostic_article"] in retrieved_ids(events)
    if task.get("true_category") and category:
        diag["classifier_correct"] = category == task["true_category"]
    return {"id": task["id"], "kind": task["kind"], "passed": all(checks.values()), "checks": checks,
            "failed": [k for k, v in checks.items() if not v], "diagnostics": diag,
            "stop_reason": result["stop_reason"], "steps": result["steps"], "tools": called,
            "predicted_category": category, "answer": result["answer"],
            "tokens_in": result["tokens_in"], "tokens_out": result["tokens_out"],
            "cost_usd": result["cost_usd"], "seconds": result["seconds"],
            "decoding": result["decoding"], "trace": str(Path(result["trace"]).relative_to(ROOT))}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "tasks": n,
        "passed": sum(r["passed"] for r in rows),
        "pass_rate": round(sum(r["passed"] for r in rows) / n, 3),
        "mean_steps": round(statistics.mean(r["steps"] for r in rows), 2),
        "mean_tokens_in": round(statistics.mean(r["tokens_in"] for r in rows), 1),
        "mean_tokens_out": round(statistics.mean(r["tokens_out"] for r in rows), 1),
        "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in rows), 8),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 8),
        "mean_seconds": round(statistics.mean(r["seconds"] for r in rows), 2),
        "p95_seconds": sorted(r["seconds"] for r in rows)[max(0, round(0.95 * n) - 1)],
        "stop_reasons": {s: sum(r["stop_reason"] == s for r in rows) for s in sorted({r["stop_reason"] for r in rows})},
    }


def log_mlflow(label: str, cfg: dict, agent: Agent, summary: dict, results_path: Path, trace_dir: Path) -> str:
    uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5002")
    try:
        urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=3)
    except Exception as exc:
        return f"MLflow not reachable at {uri} ({exc.__class__.__name__}); run not logged"
    import mlflow

    from agent import git_commit

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg["eval"]["experiment"])
    with mlflow.start_run(run_name=label) as run:
        mlflow.log_params({
            "label": label, "model": cfg["llm"]["model"], "temperature": cfg["agent"]["temperature"],
            "decoding": agent.decoding, "step_budget": cfg["agent"]["step_budget"],
            "allowlist": ",".join(cfg["agent"]["allowlist"]), "prompt": agent.prompt_file,
            "prompt_hash": agent.prompt_hash, "tasks_file": cfg["eval"]["tasks"],
            "price_in_per_mtok": cfg["pricing"]["price_in_per_mtok"],
            "price_out_per_mtok": cfg["pricing"]["price_out_per_mtok"],
        })
        mlflow.set_tags({"git_commit": git_commit(), "lab": "5"})
        mlflow.log_metrics({k: v for k, v in summary.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(results_path))
        mlflow.log_artifacts(str(trace_dir), artifact_path="traces")
        return f"logged to MLflow experiment {cfg['eval']['experiment']}, run {run.info.run_id}"


def run(args) -> int:
    cfg = load_config(args.overrides)
    tasks = load_tasks(ROOT / cfg["eval"]["tasks"])
    if args.only:
        tasks = [t for t in tasks if t["id"] in args.only.split(",")]
    agent = Agent(cfg)
    trace_dir = ROOT / cfg["traces_dir"] / f"eval-{args.label}"
    rows = []
    print(f"{args.label}: {len(tasks)} tasks, T={cfg['agent']['temperature']}, budget {cfg['agent']['step_budget']}")
    for task in tasks:
        result = agent.run(task["task"], trace_dir / f"{task['id']}.jsonl", run_id=f"{args.label}-{task['id']}")
        row = score(task, result)
        rows.append(row)
        mark = "PASS" if row["passed"] else "FAIL " + ",".join(row["failed"])
        print(f"  {task['id']} {task['kind']:<16} {row['stop_reason']:<16} steps {row['steps']} "
              f"tools {'>'.join(row['tools']) or '-':<26} {mark}")
    summary = summarize(rows)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    out = EVIDENCE / f"eval-{args.label}.json"
    out.write_text(json.dumps({"label": args.label, "temperature": cfg["agent"]["temperature"],
                               "decoding": agent.decoding, "step_budget": cfg["agent"]["step_budget"],
                               "model": cfg["llm"]["model"], "prompt_hash": agent.prompt_hash,
                               "summary": summary, "tasks": rows}, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary))
    print(f"results: {out.relative_to(ROOT)}   traces: {trace_dir.relative_to(ROOT)}/")
    if not args.no_mlflow:
        print(log_mlflow(args.label, cfg, agent, summary, out, trace_dir))
    return 0


def compare(args) -> int:
    runs = [json.loads((EVIDENCE / f"eval-{label}.json").read_text()) for label in args.labels]
    print("| run | temperature | decoding | pass rate | mean steps | mean tokens in / out | mean cost per task, USD | mean s per task | stop reasons |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        s = r["summary"]
        stops = ", ".join(f"{k} {v}" for k, v in s["stop_reasons"].items())
        print(f"| {r['label']} | {r['temperature']} | {r['decoding']} | {s['passed']}/{s['tasks']} = {s['pass_rate']:.2f} "
              f"| {s['mean_steps']:.2f} | {s['mean_tokens_in']:.0f} / {s['mean_tokens_out']:.0f} "
              f"| {s['mean_cost_usd']:.6f} | {s['mean_seconds']:.2f} | {stops} |")
    print()
    print("| task | kind | " + " | ".join(r["label"] for r in runs) + " |")
    print("|---|---|" + "---|" * len(runs))
    for i, t in enumerate(runs[0]["tasks"]):
        cells = []
        for r in runs:
            row = r["tasks"][i]
            cells.append(("pass" if row["passed"] else "FAIL: " + ", ".join(row["failed"]))
                         + f" ({'>'.join(row['tools']) or 'no tools'}, {row['stop_reason']})")
        print(f"| {t['id']} | {t['kind']} | " + " | ".join(cells) + " |")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--only", help="comma-separated task ids")
    r.add_argument("--no-mlflow", action="store_true")
    r.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    c = sub.add_parser("compare")
    c.add_argument("labels", nargs="+")
    args = p.parse_args()
    return run(args) if args.cmd == "run" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
