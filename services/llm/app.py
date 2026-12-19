"""LLM service: a thin container that answers questions over the news corpus (the Lab 3 RAG path).

Endpoints: /ask (retrieve + answer), /retrieve (top-k chunks only; the agent's tool in Lab 5),
/metrics, /health/live, /health/ready.

It embeds the question, retrieves top-k chunks from pgvector and calls the LLM server over HTTP (vLLM
outside the cluster, or an API). Model, prompt files, top-k and every other setting come from
configs/llm.yaml, mounted from a ConfigMap built from the same file; the only cluster-specific values
(LLM URL, database host) are environment overrides from the ConfigMap llm-env.

Health contract
  /health/live   200 while the process runs
  /health/ready  200 only when the embedding model is loaded, the index for this config exists and the
                 LLM server serves the configured model (checked at most every 15 s)
"""

from __future__ import annotations

import os
import threading
import time

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel

import rag_index
from lineage import dvc_md5
from llm_common import LLM, index_id, load_config, prompt_text

REQUESTS = Counter("llm_requests_total", "Requests served", ["endpoint", "status"])
LATENCY = Histogram("llm_request_latency_seconds", "End-to-end latency per endpoint", ["endpoint"],
                    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32))
TOKENS = Counter("llm_tokens_total", "Tokens reported by the LLM server", ["direction"])
READY = Gauge("llm_service_ready", "1 when the service can answer")

state: dict = {"cfg": None, "embedder": None, "index_id": None, "error": "starting", "llm_ok_at": 0.0}


def config() -> dict:
    cfg = load_config()
    if os.environ.get("LLM_BASE_URL"):  # in the cluster, the vLLM server on the host
        cfg["llm"]["base_url"] = os.environ["LLM_BASE_URL"]
        cfg["judge"]["base_url"] = os.environ["LLM_BASE_URL"]
    return cfg


def startup() -> None:
    while state["embedder"] is None:
        try:
            cfg = config()
            idx = index_id(cfg, dvc_md5(rag_index.ROOT))
            conn = rag_index.connect()
            info = rag_index.index_info(conn, idx)
            conn.close()
            if info is None:
                raise RuntimeError(f"index {idx} for this config does not exist; run make index")
            embedder = rag_index.Embedder(cfg)
            state.update(cfg=cfg, index_id=idx, embedder=embedder, index_info=info, error=None)
            print(f"retrieval ready: index {idx}, {info}", flush=True)
        except Exception as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"[:300]
            print(f"not ready: {state['error']}", flush=True)
            time.sleep(15)


def llm_available() -> bool:
    if time.time() - state["llm_ok_at"] < 15:
        return True
    try:
        LLM(state["cfg"]["llm"]).check_model()
    except BaseException as exc:  # check_model raises SystemExit on a wrong model
        state["error"] = f"LLM server: {exc}"[:300]
        return False
    state["llm_ok_at"] = time.time()
    return True


app = FastAPI(title="news RAG service")
app.mount("/metrics", make_asgi_app())


@app.on_event("startup")
def start() -> None:
    READY.set(0)
    threading.Thread(target=startup, daemon=True).start()


class Question(BaseModel):
    question: str


class Query(BaseModel):
    query: str
    k: int = 3


@app.get("/health/live")
def live() -> dict:
    return {"status": "alive"}


@app.get("/health/ready")
def ready(response: Response) -> dict:
    ok = state["embedder"] is not None and llm_available()
    READY.set(int(ok))
    if not ok:
        response.status_code = 503
        return {"ready": False, "reason": state["error"]}
    cfg = state["cfg"]
    return {"ready": True, "model": cfg["llm"]["model"], "llm_url": cfg["llm"]["base_url"],
            "index_id": state["index_id"], "top_k": cfg["retrieval"]["top_k"]}


@app.post("/retrieve")
def retrieve(q: Query) -> dict:
    """The Lab 3 retriever alone, for the agent (Lab 5): top-k chunks for a query, no LLM call."""
    start = time.perf_counter()
    if state["embedder"] is None:
        REQUESTS.labels("retrieve", "503").inc()
        raise HTTPException(503, "not ready")
    if not q.query.strip() or not 1 <= q.k <= 10:
        REQUESTS.labels("retrieve", "422").inc()
        raise HTTPException(422, "query must be non-empty and 1 <= k <= 10")
    try:
        vec = state["embedder"].queries([q.query])[0]
        conn = rag_index.connect()
        hits = rag_index.search(conn, state["index_id"], vec, q.k)
        conn.close()
    except Exception as exc:
        REQUESTS.labels("retrieve", "500").inc()
        raise HTTPException(500, f"retrieve failed: {exc}") from exc
    REQUESTS.labels("retrieve", "200").inc()
    seconds = time.perf_counter() - start
    LATENCY.labels("retrieve").observe(seconds)
    return {"hits": [{"article_id": h["article_id"], "chunk_id": h["chunk_id"], "text": h["text"],
                      "distance": round(h["distance"], 4)} for h in hits],
            "k": q.k, "index_id": state["index_id"], "seconds": round(seconds, 3)}


@app.post("/ask")
def ask(q: Question) -> dict:
    start = time.perf_counter()
    if state["embedder"] is None:
        REQUESTS.labels("ask", "503").inc()
        raise HTTPException(503, "not ready")
    cfg = state["cfg"]
    k = cfg["retrieval"]["top_k"]
    try:
        vec = state["embedder"].queries([q.question])[0]
        conn = rag_index.connect()
        hits = rag_index.search(conn, state["index_id"], vec, k)
        conn.close()
        context = "\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits, start=1))
        llm = LLM(cfg["llm"])
        answer = llm.complete(prompt_text(cfg, "answer").format(context=context, question=q.question))
    except Exception as exc:
        REQUESTS.labels("ask", "500").inc()
        raise HTTPException(500, f"ask failed: {exc}") from exc
    if not answer:
        REQUESTS.labels("ask", "502").inc()
        raise HTTPException(502, "LLM server returned no answer")
    TOKENS.labels("in").inc(llm.stats.tokens_in)
    TOKENS.labels("out").inc(llm.stats.tokens_out)
    REQUESTS.labels("ask", "200").inc()
    seconds = time.perf_counter() - start
    LATENCY.labels("ask").observe(seconds)
    return {"answer": answer, "articles": [h["article_id"] for h in hits], "top_k": k,
            "model": cfg["llm"]["model"], "prompt": cfg["prompts"]["answer"],
            "tokens_in": llm.stats.tokens_in, "tokens_out": llm.stats.tokens_out,
            "seconds": round(seconds, 3)}
