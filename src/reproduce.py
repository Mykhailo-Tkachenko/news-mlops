"""Reproduce a registered model from the two ids stored on its version.

Steps:
  1. find the registered version (alias `champion` by default) and read its tags
     `data_hash` (DVC md5 of the raw data) and `git_commit` (code)
  2. check out that commit into a temporary git worktree
  3. check that the commit's .dvc pointer holds the same hash, then `dvc pull` that data
  4. run the commit's own src/train.py there, which logs a new MLflow run tagged
     `reproduces=<original run id>`
  5. compare val and test macro-F1 with the registered run; exit 0 only if both are within tolerance
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "news-category-classifier"
POINTER = "data/raw/News_Category_Dataset_v3.json.dvc"
COMPARED = ("val_macro_f1", "test_macro_f1")


def run(cmd: list[str], cwd: Path, env: dict | None = None) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True, env=env)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--alias", default="champion", help="registered-model alias to reproduce")
    p.add_argument("--version", help="registered model version number (instead of --alias)")
    p.add_argument("--tolerance", type=float, default=0.005, help="allowed absolute macro-F1 difference")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5001")
    client = MlflowClient()

    if args.version:
        version = client.get_model_version(MODEL_NAME, args.version)
    else:
        version = client.get_model_version_by_alias(MODEL_NAME, args.alias)
    tags = version.tags
    data_hash, commit, run_id = tags["data_hash"], tags["git_commit"], tags["run_id"]
    original = client.get_run(run_id).data.metrics
    print(f"reproducing {MODEL_NAME} v{version.version}: data_hash={data_hash} git_commit={commit}")

    with tempfile.TemporaryDirectory(prefix="news-mlops-repro-") as tmp:
        work = Path(tmp) / "checkout"
        run(["git", "worktree", "add", "--detach", str(work), commit], cwd=ROOT)
        try:
            pointer = yaml.safe_load((work / POINTER).read_text())["outs"][0]["md5"]
            if pointer != data_hash:
                print(f"commit {commit[:8]} points at data {pointer}, but the model says {data_hash}")
                return 1

            # Reuse the main checkout's DVC cache so a pull does not download what we already have.
            local = work / ".dvc" / "config.local"
            local.write_text(f"[cache]\n    dir = {ROOT / '.dvc' / 'cache'}\n")
            env = dict(os.environ)
            env.setdefault("AWS_ACCESS_KEY_ID", env.get("MINIO_ROOT_USER", ""))
            env.setdefault("AWS_SECRET_ACCESS_KEY", env.get("MINIO_ROOT_PASSWORD", ""))
            run([sys.executable, "-m", "dvc", "pull"], cwd=work, env=env)

            result = Path(tmp) / "result.json"
            run(
                [sys.executable, "src/train.py", "--result-json", str(result),
                 "--tag", f"reproduces={run_id}"],
                cwd=work,
                env=env,
            )
            new = json.loads(result.read_text())["model"]["metrics"]
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(work)], cwd=ROOT, check=False)

    print(f"\n| metric | registered run {run_id[:8]} | reproduced | difference | within {args.tolerance} |")
    print("|---|---|---|---|---|")
    ok = True
    for key in COMPARED:
        diff = abs(new[key] - original[key])
        good = diff <= args.tolerance
        ok &= good
        print(f"| {key} | {original[key]:.4f} | {new[key]:.4f} | {diff:.4f} | {'yes' if good else 'NO'} |")
    print("\nREPRODUCED" if ok else "\nNOT REPRODUCED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
