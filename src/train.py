"""Train the baselines on a time-based split and track them in MLflow.

Two runs per invocation, on the same data and the same split:
  1. rule:  always predict the majority class of the training period
  2. model: TF-IDF (word 1-2 grams) + logistic regression

Every run is tagged with the DVC hash of the data and the git commit of the code.
With --register the model run is also registered as a model version with the same two tags;
with --promote that version also gets the alias `champion`, which Lab 4 loads.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
import sklearn
from mlflow import MlflowClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dags"))  # news_cleaning: the same rules as the Airflow pipeline
sys.path.insert(0, str(ROOT / "src"))

from news_cleaning import clean_frame

from lineage import RAW_NAME, dvc_md5, git_commit, git_dirty, verify_data

EXPERIMENT = "news-category-baselines"
MODEL_NAME = "news-category-classifier"
RAW_FILE = ROOT / "data" / "raw" / RAW_NAME

# Half-open [start, end) date ranges. The split is by time, never random (design.md 5.4).
PERIOD = ("2012-02-01", "2018-01-01")
SPLITS = {
    "train": ("2012-02-01", "2016-10-01"),
    "val": ("2016-10-01", "2017-01-01"),
    "test": ("2017-01-01", "2018-01-01"),
}


def load_clean() -> tuple[pd.DataFrame, dict]:
    raw = pd.read_json(RAW_FILE, lines=True, convert_dates=False)
    raw = raw[(raw["date"] >= PERIOD[0]) & (raw["date"] < PERIOD[1])]
    raw = raw.drop(columns=["authors"], errors="ignore")  # personal data is never used
    df, stats = clean_frame(raw)
    df["text"] = (df["headline"] + " " + df["short_description"]).str.strip()
    df["day"] = df["article_date"].astype(str)  # ISO date, compares correctly as text
    return df.reset_index(drop=True), stats


def split_by_time(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        name: df[(df["day"] >= lo) & (df["day"] < hi)] for name, (lo, hi) in SPLITS.items()
    }


def score(y_true, y_pred, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
    }


def build_model(args: argparse.Namespace) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=args.max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(C=args.C, max_iter=args.max_iter, class_weight="balanced"),
            ),
        ]
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--register", action="store_true", help="register the model as a new version")
    p.add_argument("--promote", action="store_true", help="give the registered version the alias champion")
    p.add_argument("--allow-dirty", action="store_true", help="allow --register with uncommitted changes")
    p.add_argument("--max-features", type=int, default=100_000)
    p.add_argument("--C", type=float, default=5.0)
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--experiment", default=EXPERIMENT)
    p.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE", help="extra run tag")
    p.add_argument("--result-json", help="write the metrics and run ids to this file")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5001")
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")

    ok, expected, actual = verify_data(ROOT)
    if not ok:
        print(f"data mismatch: git records {expected}, the file on disk is {actual}.\n"
              "Run `make pull-data` to restore the recorded version.")
        return 1
    dirty = git_dirty(ROOT)
    if args.register and dirty and not args.allow_dirty:
        print("refusing to register: tracked files have uncommitted changes, so the commit tag "
              "would not describe the code. Commit first (or pass --allow-dirty).")
        return 1

    lineage = {
        "data_hash": dvc_md5(ROOT),
        "git_commit": git_commit(ROOT),
        "git_dirty": str(dirty).lower(),
    }
    lineage.update(dict(item.split("=", 1) for item in args.tag))

    df, cleaning = load_clean()
    parts = split_by_time(df)
    sizes = {f"{name}_rows": len(part) for name, part in parts.items()}
    print("cleaning:", cleaning)
    print("split sizes:", sizes)

    mlflow.set_experiment(args.experiment)
    train, val, test = parts["train"], parts["val"], parts["test"]
    summary_dict = {"cleaning": cleaning, "splits": SPLITS, **sizes}
    results: dict[str, dict] = {}

    # Run 1: the rule.
    majority = train["category"].value_counts().idxmax()
    with mlflow.start_run(run_name="rule_majority_class") as run:
        mlflow.set_tags({**lineage, "model_type": "rule"})
        mlflow.log_params({"model_type": "majority_class", "majority_class": majority, **sizes})
        metrics = {
            **score(val["category"], [majority] * len(val), "val"),
            **score(test["category"], [majority] * len(test), "test"),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_dict(summary_dict, "data_summary.json")
        results["rule"] = {"run_id": run.info.run_id, "metrics": metrics}

    # Run 2: the trained model.
    model = build_model(args)
    with mlflow.start_run(run_name="tfidf_logreg") as run:
        mlflow.set_tags({**lineage, "model_type": "tfidf_logreg"})
        mlflow.log_params(
            {
                "model_type": "tfidf_logreg",
                "ngram_range": "1-2",
                "min_df": 3,
                "max_features": args.max_features,
                "C": args.C,
                "max_iter": args.max_iter,
                "class_weight": "balanced",
                "sklearn_version": sklearn.__version__,
                **sizes,
            }
        )
        model.fit(train["text"], train["category"])
        metrics = {
            **score(val["category"], model.predict(val["text"]), "val"),
            **score(test["category"], model.predict(test["text"]), "test"),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_dict(summary_dict, "data_summary.json")
        results["model"] = {"run_id": run.info.run_id, "metrics": metrics}

        if args.register:
            info = mlflow.sklearn.log_model(
                model, name="model", pip_requirements=[f"scikit-learn=={sklearn.__version__}"]
            )
            version = mlflow.register_model(info.model_uri, MODEL_NAME)
            client = MlflowClient()
            for key, value in {**lineage, "run_id": run.info.run_id}.items():
                client.set_model_version_tag(MODEL_NAME, version.version, key, str(value))
            results["model"]["registered_version"] = version.version
            if args.promote:
                # The version that served until now stays reachable as `previous` (rollback target).
                try:
                    old = client.get_model_version_by_alias(MODEL_NAME, "champion")
                    client.set_registered_model_alias(MODEL_NAME, "previous", old.version)
                except Exception:  # first registration: no champion yet
                    pass
                client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
                results["model"]["alias"] = "champion"

    print(f"\ndata_hash={lineage['data_hash']}  git_commit={lineage['git_commit']}")
    print("\n| run | val macro-F1 | val accuracy | test macro-F1 | test accuracy |")
    print("|---|---|---|---|---|")
    for name, item in results.items():
        m = item["metrics"]
        print(f"| {name} | {m['val_macro_f1']:.4f} | {m['val_accuracy']:.4f} "
              f"| {m['test_macro_f1']:.4f} | {m['test_accuracy']:.4f} |")

    if args.result_json:
        Path(args.result_json).write_text(json.dumps({"lineage": lineage, **results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
