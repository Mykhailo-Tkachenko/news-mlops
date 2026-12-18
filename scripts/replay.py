"""Replay held-out articles through the ML service; optionally inject a documented shift first.

    python scripts/replay.py --mode baseline --n 300           # unchanged rows: the no-drift window
    python scripts/replay.py --mode shift --n 300 --fraction 0.4

The shift: in a random FRACTION of the rows the short description is removed (sent as ""), as if the
upstream feed stopped sending summaries for some articles. It moves desc_len_tokens and has_description
directly, oov_rate and the predicted category indirectly. Rows come from the replay pool (validation
period, never in the reference window). Every row's true label is posted to /feedback afterwards, as an
editor's correction arriving late.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from monitoring_data import reference_and_pool  # noqa: E402

SEEDS = {"baseline": 1, "shift": 2}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--url", default="http://localhost:8080", help="ML service base URL")
    p.add_argument("--mode", choices=["baseline", "shift"], required=True)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--fraction", type=float, default=0.4, help="share of rows shifted (mode shift)")
    p.add_argument("--no-feedback", action="store_true")
    args = p.parse_args()

    _, pool = reference_and_pool()
    rows = pool.sample(n=args.n, random_state=SEEDS[args.mode]).reset_index(drop=True)
    shifted = set()
    if args.mode == "shift":
        shifted = set(rows.sample(frac=args.fraction, random_state=3).index)
        rows.loc[list(shifted), "short_description"] = ""

    session, stats, ids, latencies = requests.Session(), Counter(), [], []
    start = time.time()
    for i, row in rows.iterrows():
        t0 = time.perf_counter()
        r = session.post(f"{args.url}/predict", timeout=30,
                         json={"headline": row["headline"], "short_description": row["short_description"]})
        latencies.append(time.perf_counter() - t0)
        stats[r.status_code] += 1
        ids.append((r.json()["request_id"], row["category"]) if r.ok else None)
    if not args.no_feedback:
        for item in ids:
            if item:
                session.post(f"{args.url}/feedback", timeout=30,
                             json={"request_id": item[0], "true_category": item[1]})
    print(f"mode={args.mode} rows={len(rows)} shifted_rows={len(shifted)} "
          f"status={dict(stats)} seconds={time.time() - start:.1f}")
    lat = sorted(latencies)
    print(f"client-side latency of /predict: p50={statistics.median(lat) * 1000:.0f} ms "
          f"p95={lat[max(0, round(0.95 * len(lat)) - 1)] * 1000:.0f} ms (through kubectl port-forward)")
    return 0 if stats.get(200, 0) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
