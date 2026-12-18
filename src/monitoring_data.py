"""Reference window and replay pool for drift monitoring, both from the DVC-versioned raw data.

Reference window: 2,000 articles of the validation period (2016-10 to 2016-12), the period right after
the training data, which the registered model was selected on. Replay pool: the other validation
articles, never in the reference, so a replay of unchanged rows is a fair "no drift" baseline.

    python src/monitoring_data.py reference   # build the reference for the champion and log it to its run
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dags"))
sys.path.insert(0, str(ROOT / "src"))

from news_features import FEATURE_COLUMNS, article_features, model_vocabulary  # noqa: E402

REFERENCE_SIZE = 2000
SEED = 0
REFERENCE_ARTIFACT = "monitoring/reference.parquet"


def validation_rows() -> pd.DataFrame:
    from train import load_clean, split_by_time

    df, _ = load_clean()
    return split_by_time(df)["val"].reset_index(drop=True)


def reference_and_pool() -> tuple[pd.DataFrame, pd.DataFrame]:
    val = validation_rows()
    reference = val.sample(n=REFERENCE_SIZE, random_state=SEED)
    pool = val.drop(reference.index)
    return reference.reset_index(drop=True), pool.reset_index(drop=True)


def build_reference(model_name: str, alias: str) -> str:
    """Features and predictions of the aliased model on the reference rows, logged to that model's run."""
    import mlflow
    from mlflow import MlflowClient

    client = MlflowClient()
    version = client.get_model_version_by_alias(model_name, alias)
    model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
    vocab = model_vocabulary(model)
    reference, _ = reference_and_pool()
    feats = pd.DataFrame([article_features(h, d, vocab)
                          for h, d in zip(reference["headline"], reference["short_description"])])
    feats["prediction"] = model.predict(reference["text"])
    feats["true_category"] = reference["category"].values
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "reference.parquet"
        feats[FEATURE_COLUMNS + ["prediction", "true_category"]].to_parquet(path, index=False)
        client.log_artifact(version.run_id, str(path), artifact_path="monitoring")
    client.set_model_version_tag(model_name, version.version, "reference_window",
                                 f"validation 2016-10-01..2017-01-01, {REFERENCE_SIZE} rows, seed {SEED}")
    return f"{model_name} v{version.version}: {len(feats)} reference rows logged to run {version.run_id}"


if __name__ == "__main__":
    os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5002")
    if sys.argv[1:2] == ["reference"]:
        print(build_reference(os.environ.get("MODEL_NAME", "news-category-classifier"),
                              os.environ.get("MODEL_ALIAS", "champion")))
    else:
        print("usage: python src/monitoring_data.py reference")
        sys.exit(2)
