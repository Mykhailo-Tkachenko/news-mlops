"""Drift job (Kubernetes CronJob): compare the current window of served requests with the reference.

  reference  monitoring/reference.parquet logged to the run of the model behind the alias
  current    requests the ML service logged in the last WINDOW_MINUTES
  output     per-feature drift scores, share of drifted columns, prediction drift, quality once labels
             arrive, window freshness -> Prometheus Pushgateway; an HTML report next to the request log

Scores: normed Wasserstein distance for numeric features, Jensen-Shannon distance for the predicted
category. Both grow with drift (0 = same distribution). Thresholds are in the alert rules, not here.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

FEATURES = ["headline_len_tokens", "desc_len_tokens", "has_description", "oov_rate"]
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = os.environ.get("MODEL_NAME", "news-category-classifier")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "champion")
LOG_DIR = Path(os.environ.get("REQUEST_LOG_DIR", "/logs"))
WINDOW_MINUTES = int(os.environ.get("WINDOW_MINUTES", "10"))
MIN_ROWS = int(os.environ.get("MIN_ROWS", "50"))
MIN_LABELS = int(os.environ.get("MIN_LABELS", "50"))
PUSHGATEWAY = os.environ.get("PUSHGATEWAY_URL", "http://pushgateway:9091")


def read_jsonl(prefix: str, since: datetime) -> pd.DataFrame:
    rows = []
    for path in sorted(LOG_DIR.glob(f"{prefix}-*.jsonl")):
        with path.open() as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df[df["ts"] >= since]


def load_reference() -> tuple[pd.DataFrame, str]:
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(TRACKING_URI)
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    path = mlflow.artifacts.download_artifacts(run_id=version.run_id,
                                               artifact_path="monitoring/reference.parquet")
    return pd.read_parquet(path), version.version


def drift_scores(reference: pd.DataFrame, current: pd.DataFrame) -> tuple[dict, float, str]:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    cols = FEATURES + ["prediction"]
    definition = DataDefinition(numerical_columns=FEATURES, categorical_columns=["prediction"])
    report = Report([DataDriftPreset(num_method="wasserstein", cat_method="jensenshannon")])
    snapshot = report.run(Dataset.from_pandas(current[cols].astype({c: float for c in FEATURES}),
                                              data_definition=definition),
                          Dataset.from_pandas(reference[cols].astype({c: float for c in FEATURES}),
                                              data_definition=definition))
    scores, share = {}, 0.0
    for metric in snapshot.dict()["metrics"]:
        name = metric.get("metric_name", "")
        if name.startswith("ValueDrift(column="):
            column = name.split("column=", 1)[1].split(",", 1)[0]
            scores[column] = float(metric["value"])
        elif name.startswith("DriftedColumnsCount"):
            share = float(metric["value"]["share"])
    html_path = LOG_DIR / "reports" / f"drift-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.html"
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))
    return scores, share, str(html_path)


def quality(current: pd.DataFrame, since: datetime) -> dict:
    labels = read_jsonl("feedback", since)
    if labels.empty:
        return {"labels": 0}
    joined = current.merge(labels[["request_id", "true_category"]], on="request_id")
    if len(joined) < MIN_LABELS:
        return {"labels": len(joined)}
    from sklearn.metrics import accuracy_score, f1_score

    present = sorted(set(joined["true_category"]))
    return {
        "labels": len(joined),
        "macro_f1": float(f1_score(joined["true_category"], joined["prediction"], labels=present,
                                   average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(joined["true_category"], joined["prediction"])),
    }


def push(values: dict, feature_scores: dict) -> None:
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    registry = CollectorRegistry()
    for name, (value, doc) in values.items():
        Gauge(name, doc, registry=registry).set(value)
    if feature_scores:
        score = Gauge("news_drift_score", "Drift score per column (Wasserstein normed / Jensen-Shannon)",
                      ["feature"], registry=registry)
        for feature, value in feature_scores.items():
            score.labels(feature).set(value)
    push_to_gateway(PUSHGATEWAY, job="news_drift", registry=registry)


def main() -> int:
    now = datetime.now(timezone.utc)
    since = now - timedelta(minutes=WINDOW_MINUTES)
    current = read_jsonl("requests", since)
    rows = len(current)
    newest = current["ts"].max().timestamp() if rows else 0.0
    values = {
        "news_drift_job_last_run_timestamp": (time.time(), "When the drift job last ran"),
        "news_window_rows": (rows, f"Requests in the current window ({WINDOW_MINUTES} min)"),
        "news_window_newest_request_timestamp": (newest, "Timestamp of the newest request in the window"),
    }
    summary = {"window_minutes": WINDOW_MINUTES, "rows": rows}
    scores: dict = {}
    if rows >= MIN_ROWS:
        reference, version = load_reference()
        scores, share, html = drift_scores(reference, current)
        values["news_drift_share"] = (share, "Share of drifted columns (Evidently)")
        q = quality(current, since)
        values["news_window_labels"] = (q["labels"], "Requests in the window with a late label")
        if "macro_f1" in q:
            values["news_quality_macro_f1"] = (q["macro_f1"], "Macro-F1 on labelled requests")
            values["news_quality_accuracy"] = (q["accuracy"], "Accuracy on labelled requests")
        summary.update(model_version=version, drift_scores=scores, drift_share=share, quality=q, report=html)
    else:
        summary["skipped"] = f"fewer than {MIN_ROWS} requests in the window"
    push(values, scores)
    print(json.dumps(summary, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
