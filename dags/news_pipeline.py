"""Logic of the news ETL.

Every function takes the start of the data interval and nothing else about time:
the batch is one calendar month, and the code never reads the clock.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import pandas as pd
from news_cleaning import CANONICAL_CATEGORIES, clean_frame, token_count
from sqlalchemy import create_engine, text

RAW_FILE = Path(os.environ.get("RAW_FILE", "/opt/airflow/data/raw/News_Category_Dataset_v3.json"))
INTERIM_DIR = Path(os.environ.get("INTERIM_DIR", "/opt/airflow/data/interim"))

FEATURE_VERSION = "v1"
# Assumption: the smallest real month in 2012-02..2017-12 has 2,029 rows.
MIN_ROWS = 1500
RAW_COLUMNS = ["link", "headline", "category", "short_description", "date"]
FAULTS = ["none", "unknown_category", "few_rows", "missing_column"]

# Cleaning rules and the category mapping live in news_cleaning.py (shared with training).

DDL = [
    "CREATE SCHEMA IF NOT EXISTS raw",
    "CREATE SCHEMA IF NOT EXISTS dwh",
    "CREATE SCHEMA IF NOT EXISTS features",
    """CREATE TABLE IF NOT EXISTS raw.articles (
        batch_start date NOT NULL,
        link text NOT NULL,
        headline text,
        category text,
        short_description text,
        article_date date NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS dwh.articles (
        batch_start date NOT NULL,
        article_id text NOT NULL,
        link text NOT NULL,
        headline text NOT NULL,
        short_description text NOT NULL,
        raw_category text NOT NULL,
        category text NOT NULL,
        article_date date NOT NULL,
        PRIMARY KEY (batch_start, article_id)
    )""",
    """CREATE TABLE IF NOT EXISTS dwh.batch_status (
        batch_start date PRIMARY KEY,
        status text NOT NULL,
        rows_dwh integer,
        problems text
    )""",
    """CREATE TABLE IF NOT EXISTS features.article_features (
        article_id text NOT NULL,
        feature_version text NOT NULL,
        batch_start date NOT NULL,
        event_timestamp timestamp NOT NULL,
        headline_len_tokens integer NOT NULL,
        desc_len_tokens integer NOT NULL,
        has_description boolean NOT NULL,
        PRIMARY KEY (article_id, feature_version, batch_start)
    )""",
]


def window(start) -> tuple[date, date]:
    """The calendar month that begins at the start of the data interval."""
    lo = date(start.year, start.month, 1)
    hi = date(lo.year + (lo.month == 12), lo.month % 12 + 1, 1)
    return lo, hi


def batch_dir(start) -> Path:
    return INTERIM_DIR / f"{start.year:04d}-{start.month:02d}"


def engine():
    return create_engine(os.environ["WAREHOUSE_DSN"])


def ensure_schema(conn) -> None:
    for statement in DDL:
        conn.execute(text(statement))


def extract(start, fault: str = "none") -> dict:
    lo, hi = window(start)
    parts = []
    # ISO date strings compare correctly as text, so the file is filtered chunk by chunk.
    for chunk in pd.read_json(RAW_FILE, lines=True, chunksize=50_000, convert_dates=False):
        parts.append(chunk[(chunk["date"] >= str(lo)) & (chunk["date"] < str(hi))])
    df = pd.concat(parts, ignore_index=True)
    df = df.drop(columns=["authors"], errors="ignore")  # personal data never leaves extract

    # Deliberately broken batches, used to prove that the gates fail.
    if fault == "unknown_category":
        df.loc[df.index[: len(df) // 20], "category"] = "BREAKING NEWS"
    elif fault == "few_rows":
        df = df.sample(frac=0.1, random_state=0)
    elif fault == "missing_column":
        df = df.drop(columns=["headline"])

    out = batch_dir(start)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "extracted.parquet", index=False)
    return {"batch_start": str(lo), "rows": len(df), "fault": fault}


def validate(start) -> dict:
    lo, hi = window(start)
    df = pd.read_parquet(batch_dir(start) / "extracted.parquet")
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"schema: missing columns {missing}")
    if df.empty:
        raise ValueError("schema: the batch is empty")
    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"schema: {int(dates.isna().sum())} unparseable dates")
    if (dates < pd.Timestamp(lo)).any() or (dates >= pd.Timestamp(hi)).any():
        raise ValueError("range: dates outside the data interval")
    return {"rows": len(df)}


def transform(start) -> dict:
    out = batch_dir(start)
    df, stats = clean_frame(pd.read_parquet(out / "extracted.parquet"))
    df.to_parquet(out / "cleaned.parquet", index=False)
    (out / "transform_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load(start) -> dict:
    """Idempotent: the interval is deleted and re-inserted in one transaction."""
    lo, _ = window(start)
    out = batch_dir(start)
    raw = pd.read_parquet(out / "extracted.parquet").rename(columns={"date": "article_date"})
    raw["article_date"] = pd.to_datetime(raw["article_date"]).dt.date
    clean = pd.read_parquet(out / "cleaned.parquet")

    with engine().begin() as conn:
        ensure_schema(conn)
        conn.execute(text("DELETE FROM raw.articles WHERE batch_start = :b"), {"b": lo})
        conn.execute(text("DELETE FROM dwh.articles WHERE batch_start = :b"), {"b": lo})
        raw.assign(batch_start=lo).to_sql(
            "articles", conn, schema="raw", if_exists="append", index=False, method="multi", chunksize=1000
        )
        clean.assign(batch_start=lo).to_sql(
            "articles", conn, schema="dwh", if_exists="append", index=False, method="multi", chunksize=1000
        )
        conn.execute(
            text(
                """INSERT INTO dwh.batch_status (batch_start, status, rows_dwh, problems)
                   VALUES (:b, 'pending', :n, NULL)
                   ON CONFLICT (batch_start) DO UPDATE
                   SET status = 'pending', rows_dwh = :n, problems = NULL"""
            ),
            {"b": lo, "n": len(clean)},
        )
    return {"raw_rows": len(raw), "dwh_rows": len(clean)}


def build_features(start) -> dict:
    lo, _ = window(start)
    with engine().begin() as conn:
        ensure_schema(conn)
        src = pd.read_sql(
            text(
                """SELECT article_id, batch_start, headline, short_description, article_date
                   FROM dwh.articles WHERE batch_start = :b"""
            ),
            conn,
            params={"b": lo},
        )
        feats = pd.DataFrame(
            {
                "article_id": src["article_id"],
                "feature_version": FEATURE_VERSION,
                "batch_start": src["batch_start"],
                "event_timestamp": pd.to_datetime(src["article_date"]),
                "headline_len_tokens": src["headline"].map(token_count),
                "desc_len_tokens": src["short_description"].map(token_count),
            }
        )
        feats["has_description"] = feats["desc_len_tokens"] > 0
        conn.execute(
            text("DELETE FROM features.article_features WHERE batch_start = :b AND feature_version = :v"),
            {"b": lo, "v": FEATURE_VERSION},
        )
        feats.to_sql(
            "article_features", conn, schema="features", if_exists="append", index=False,
            method="multi", chunksize=1000,
        )
    return {"feature_rows": len(feats), "feature_version": FEATURE_VERSION}


def quality_check(start) -> dict:
    lo, hi = window(start)
    p = {"b": lo, "lo": lo, "hi": hi, "v": FEATURE_VERSION}
    problems: list[str] = []
    with engine().begin() as conn:
        def one(sql: str) -> int:
            return conn.execute(text(sql), p).scalar_one()

        n_raw = one("SELECT count(*) FROM raw.articles WHERE batch_start = :b")
        n_dwh = one("SELECT count(*) FROM dwh.articles WHERE batch_start = :b")
        n_feat = one(
            "SELECT count(*) FROM features.article_features WHERE batch_start = :b AND feature_version = :v"
        )
        empty = one("SELECT count(*) FROM dwh.articles WHERE batch_start = :b AND trim(headline) = ''")
        out_of_range = one(
            "SELECT count(*) FROM dwh.articles WHERE batch_start = :b AND (article_date < :lo OR article_date >= :hi)"
        )
        dup_ids = n_dwh - one("SELECT count(DISTINCT article_id) FROM dwh.articles WHERE batch_start = :b")
        cats = {r[0] for r in conn.execute(text("SELECT DISTINCT category FROM dwh.articles WHERE batch_start = :b"), p)}

        unknown = sorted(cats - CANONICAL_CATEGORIES)
        if n_dwh < MIN_ROWS:
            problems.append(f"row count {n_dwh} is below the floor {MIN_ROWS}")
        if n_dwh > n_raw:
            problems.append(f"dwh has more rows ({n_dwh}) than raw ({n_raw})")
        if n_feat != n_dwh:
            problems.append(f"feature rows {n_feat} differ from dwh rows {n_dwh}")
        if empty:
            problems.append(f"{empty} empty headlines")
        if out_of_range:
            problems.append(f"{out_of_range} rows outside the interval")
        if dup_ids:
            problems.append(f"{dup_ids} duplicated article ids")
        if unknown:
            problems.append(f"unknown categories {unknown}")

        conn.execute(
            text(
                """INSERT INTO dwh.batch_status (batch_start, status, rows_dwh, problems)
                   VALUES (:b, :s, :n, :pr)
                   ON CONFLICT (batch_start) DO UPDATE
                   SET status = :s, rows_dwh = :n, problems = :pr"""
            ),
            {"b": lo, "s": "failed" if problems else "passed", "n": n_dwh, "pr": "; ".join(problems) or None},
        )
    # raised after the status row is committed, so a failed batch is marked as failed
    if problems:
        raise ValueError("quality gate failed: " + "; ".join(problems))
    return {"raw": n_raw, "dwh": n_dwh, "features": n_feat, "status": "passed"}
