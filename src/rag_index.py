"""Ingestion and retrieval: corpus -> chunks -> embeddings -> pgvector, and question -> top-k chunks.

    make index    rebuilds the index for the current configs/llm.yaml and prints the counts.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from lineage import RAW_NAME, dvc_md5, verify_data
from llm_common import ROOT, clean_frame, index_id, load_config, pg_dsn

DDL = [
    "CREATE EXTENSION IF NOT EXISTS vector",
    "CREATE SCHEMA IF NOT EXISTS rag",
    """CREATE TABLE IF NOT EXISTS rag.indexes (
        index_id text PRIMARY KEY,
        spec jsonb NOT NULL,
        doc_count integer NOT NULL,
        chunk_count integer NOT NULL,
        built_at timestamptz NOT NULL DEFAULT now()
    )""",
    # Untyped vector column: several embedding models (dimensions) can live side by side.
    # Search is exact (no ANN index), which is fine for a few thousand chunks.
    """CREATE TABLE IF NOT EXISTS rag.chunks (
        index_id text NOT NULL,
        chunk_id text NOT NULL,
        article_id text NOT NULL,
        chunk_no integer NOT NULL,
        text text NOT NULL,
        embedding vector NOT NULL,
        PRIMARY KEY (index_id, chunk_id)
    )""",
]


# ---------- corpus and chunks ----------


def load_corpus(cfg: dict) -> pd.DataFrame:
    """Articles of the configured window, cleaned exactly like the Airflow pipeline and training."""
    raw = pd.read_json(ROOT / "data" / "raw" / RAW_NAME, lines=True, dtype=False)
    lo, hi = cfg["corpus"]["start"], cfg["corpus"]["end"]
    raw = raw[(raw["date"] >= lo) & (raw["date"] < hi)].drop(columns=["authors"], errors="ignore")
    df, _ = clean_frame(raw)
    df["text"] = (df["headline"] + ". " + df["short_description"]).str.strip(" .") + "."
    return df.reset_index(drop=True)


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    if overlap >= size:
        raise ValueError("chunking.overlap must be smaller than chunking.chunk_size")
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def make_chunks(docs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    size, overlap = cfg["chunking"]["chunk_size"], cfg["chunking"]["overlap"]
    rows = []
    for doc in docs.itertuples():
        for n, piece in enumerate(chunk_words(doc.text, size, overlap)):
            rows.append({"chunk_id": f"{doc.article_id}#{n}", "article_id": doc.article_id,
                         "chunk_no": n, "text": piece})
    return pd.DataFrame(rows)


# ---------- embeddings ----------


class Embedder:
    def __init__(self, cfg: dict):
        from sentence_transformers import SentenceTransformer

        self.cfg = cfg["embedding"]
        self.model = SentenceTransformer(self.cfg["model"], device="cpu")

    def passages(self, texts: list[str]):
        texts = [self.cfg["passage_prefix"] + t for t in texts]
        return self.model.encode(texts, batch_size=self.cfg["batch_size"], normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 500)

    def queries(self, texts: list[str]):
        texts = [self.cfg["query_prefix"] + t for t in texts]
        return self.model.encode(texts, batch_size=self.cfg["batch_size"], normalize_embeddings=True)


# ---------- pgvector ----------


def connect():
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(pg_dsn(), autocommit=False)
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def build(cfg: dict, embedder: Embedder | None = None) -> dict:
    ok, expected, actual = verify_data(ROOT)
    if not ok:
        raise SystemExit(f"data mismatch: git records {expected}, disk has {actual}; run make pull-data")
    data_hash = dvc_md5(ROOT)
    idx = index_id(cfg, data_hash)

    docs = load_corpus(cfg)
    chunks = make_chunks(docs, cfg)
    embedder = embedder or Embedder(cfg)
    vectors = embedder.passages(chunks["text"].tolist())

    conn = connect()
    with conn, conn.cursor() as cur:  # one transaction: delete and insert, so a rebuild is idempotent
        for statement in DDL:
            cur.execute(statement)
        cur.execute("DELETE FROM rag.chunks WHERE index_id = %s", (idx,))
        cur.execute("DELETE FROM rag.indexes WHERE index_id = %s", (idx,))
        with cur.copy(
            "COPY rag.chunks (index_id, chunk_id, article_id, chunk_no, text, embedding) FROM STDIN"
        ) as copy:
            for row, vec in zip(chunks.itertuples(), vectors):
                copy.write_row((idx, row.chunk_id, row.article_id, row.chunk_no, row.text, vec))
        spec = {"data_hash": data_hash, "corpus": cfg["corpus"], "chunking": cfg["chunking"],
                "embedding_model": cfg["embedding"]["model"]}
        cur.execute(
            "INSERT INTO rag.indexes (index_id, spec, doc_count, chunk_count) VALUES (%s, %s, %s, %s)",
            (idx, json.dumps(spec), len(docs), len(chunks)),
        )
    conn.close()
    return {"index_id": idx, "doc_count": len(docs), "chunk_count": len(chunks),
            "dim": int(len(vectors[0]))}


def index_info(conn, idx: str) -> dict | None:
    with conn.cursor() as cur:
        cur.execute("SELECT doc_count, chunk_count FROM rag.indexes WHERE index_id = %s", (idx,))
        row = cur.fetchone()
    return None if row is None else {"doc_count": row[0], "chunk_count": row[1]}


def search(conn, idx: str, query_vec, depth: int) -> list[dict]:
    """Nearest chunks by cosine distance, best first."""
    with conn.cursor() as cur:
        cur.execute(
            """SELECT chunk_id, article_id, text, embedding <=> %s AS distance
               FROM rag.chunks WHERE index_id = %s
               ORDER BY embedding <=> %s LIMIT %s""",
            (query_vec, idx, query_vec, depth),
        )
        return [{"chunk_id": r[0], "article_id": r[1], "text": r[2], "distance": float(r[3])}
                for r in cur.fetchall()]


def main() -> int:
    p = argparse.ArgumentParser(description="Rebuild the vector index from the corpus.")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    cfg = load_config(args.overrides)
    info = build(cfg)
    print(f"index_id={info['index_id']}  embedding={cfg['embedding']['model']}  dim={info['dim']}")
    print(f"documents: {info['doc_count']}")
    print(f"chunks:    {info['chunk_count']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
