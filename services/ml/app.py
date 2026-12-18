"""ML service: the Lab 2 classifier behind /predict, loaded from the MLflow registry by name and alias.

Health contract
  /health/live   200 while the process runs (liveness probe)
  /health/ready  200 only once the model is loaded; 503 before that, so the pod gets no traffic
Every prediction is appended to the request log (features, prediction, timestamp): the drift job's
current window. /feedback records a label that arrives later, for quality metrics.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel

from news_features import article_features, model_text, model_vocabulary

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = os.environ.get("MODEL_NAME", "news-category-classifier")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "champion")
LOG_DIR = Path(os.environ.get("REQUEST_LOG_DIR", "/logs"))
RETRY_SECONDS = float(os.environ.get("MODEL_LOAD_RETRY_SECONDS", "15"))
IMAGE_COMMIT = os.environ.get("GIT_COMMIT", "unknown")

REQUESTS = Counter("ml_requests_total", "Requests served", ["endpoint", "status"])
LATENCY = Histogram("ml_request_latency_seconds", "Request latency", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1, 2.5))
PREDICTIONS = Counter("ml_predictions_total", "Predictions by category", ["category"])
READY = Gauge("ml_model_ready", "1 when a model is loaded")
MODEL_INFO = Gauge("ml_model_info", "Loaded model version", ["name", "alias", "version", "image_commit"])

state: dict = {"model": None, "version": None, "run_id": None, "vocab": set(), "error": "not loaded yet"}
log_lock = threading.Lock()


def load_model_forever() -> None:
    """Retry until the registry answers with the aliased version; readiness stays 503 meanwhile."""
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(TRACKING_URI)
    while state["model"] is None:
        try:
            version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
            model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
            state.update(model=model, version=version.version, run_id=version.run_id,
                         vocab=model_vocabulary(model), error=None)
            READY.set(1)
            MODEL_INFO.labels(MODEL_NAME, MODEL_ALIAS, version.version, IMAGE_COMMIT).set(1)
            print(f"loaded {MODEL_NAME}@{MODEL_ALIAS} = version {version.version}", flush=True)
        except Exception as exc:  # registry down, alias missing, artifact missing: keep trying
            state["error"] = f"{type(exc).__name__}: {exc}"[:300]
            print(f"model not loaded: {state['error']}", flush=True)
            time.sleep(RETRY_SECONDS)


app = FastAPI(title="news-category ML service")
app.mount("/metrics", make_asgi_app())


@app.on_event("startup")
def start_loader() -> None:
    READY.set(0)
    threading.Thread(target=load_model_forever, daemon=True).start()


def append_log(name: str, record: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with log_lock, (LOG_DIR / f"{name}-{day}.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")


class Article(BaseModel):
    headline: str
    short_description: str = ""


class Feedback(BaseModel):
    request_id: str
    true_category: str


@app.get("/health/live")
def live() -> dict:
    return {"status": "alive"}


@app.get("/health/ready")
def ready(response: Response) -> dict:
    if state["model"] is None:
        response.status_code = 503
        return {"ready": False, "model": f"{MODEL_NAME}@{MODEL_ALIAS}", "reason": state["error"]}
    return {"ready": True, "model": f"{MODEL_NAME}@{MODEL_ALIAS}", "version": state["version"]}


@app.get("/info")
def info() -> dict:
    return {"model_name": MODEL_NAME, "alias": MODEL_ALIAS, "model_version": state["version"],
            "run_id": state["run_id"], "image_commit": IMAGE_COMMIT, "tracking_uri": TRACKING_URI}


@app.post("/predict")
def predict(article: Article) -> dict:
    start = time.perf_counter()
    model = state["model"]
    if model is None:
        REQUESTS.labels("predict", "503").inc()
        raise HTTPException(503, "model not loaded")
    try:
        text = model_text(article.headline, article.short_description)
        proba = model.predict_proba([text])[0]
        best = int(proba.argmax())
        category, confidence = str(model.classes_[best]), float(proba[best])
    except Exception as exc:
        REQUESTS.labels("predict", "500").inc()
        raise HTTPException(500, f"prediction failed: {exc}") from exc

    request_id = uuid.uuid4().hex
    features = article_features(article.headline, article.short_description, state["vocab"])
    append_log("requests", {
        "ts": datetime.now(timezone.utc).isoformat(), "request_id": request_id,
        "model_version": state["version"], **features,
        "prediction": category, "confidence": round(confidence, 4),
    })
    PREDICTIONS.labels(category).inc()
    REQUESTS.labels("predict", "200").inc()
    LATENCY.labels("predict").observe(time.perf_counter() - start)
    return {"request_id": request_id, "category": category, "confidence": round(confidence, 4),
            "model_name": MODEL_NAME, "model_version": state["version"]}


@app.post("/feedback")
def feedback(item: Feedback) -> dict:
    """A label that arrives after the prediction (an editor's correction), joined by request_id."""
    append_log("feedback", {"ts": datetime.now(timezone.utc).isoformat(), **item.model_dump()})
    REQUESTS.labels("feedback", "200").inc()
    return {"stored": True}
