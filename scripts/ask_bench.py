"""Latency and tokens of the deployed LLM service: the first N questions of the Lab 3 evaluation set.

    python scripts/ask_bench.py --url http://localhost:8181 --n 20
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://localhost:8181")
    p.add_argument("--n", type=int, default=20)
    args = p.parse_args()
    questions = [json.loads(x)["question"] for x in (ROOT / "eval/rag_questions.jsonl").read_text().splitlines()]
    lat, tin, tout, errors = [], 0, 0, 0
    for q in questions[: args.n]:
        t0 = time.perf_counter()
        r = requests.post(f"{args.url}/ask", json={"question": q}, timeout=120)
        lat.append(time.perf_counter() - t0)
        if r.ok:
            tin += r.json()["tokens_in"]
            tout += r.json()["tokens_out"]
        else:
            errors += 1
    lat.sort()
    print(f"/ask x{len(lat)}: p50={statistics.median(lat):.2f} s  p95={lat[max(0, round(0.95 * len(lat)) - 1)]:.2f} s  "
          f"errors={errors}  tokens in/out={tin}/{tout}")


if __name__ == "__main__":
    main()
