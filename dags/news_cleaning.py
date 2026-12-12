"""Cleaning rules shared by the Airflow pipeline and by training.

One definition of "clean", used in both places, so training and the warehouse cannot drift apart.
This module needs only pandas: no database, no Airflow.
"""

from __future__ import annotations

import hashlib

import pandas as pd

# The source changed its category scheme in 2014 and 2017; 42 raw names -> 33 canonical classes.
CATEGORY_MAP = {
    "PARENTS": "PARENTING",
    "HEALTHY LIVING": "WELLNESS",
    "TASTE": "FOOD & DRINK",
    "GREEN": "ENVIRONMENT",
    "STYLE": "STYLE & BEAUTY",
    "ARTS": "CULTURE & ARTS",
    "ARTS & CULTURE": "CULTURE & ARTS",
    "WORLDPOST": "WORLD NEWS",
    "THE WORLDPOST": "WORLD NEWS",
}
CANONICAL_CATEGORIES = {
    "BLACK VOICES", "BUSINESS", "COLLEGE", "COMEDY", "CRIME", "CULTURE & ARTS", "DIVORCE",
    "EDUCATION", "ENTERTAINMENT", "ENVIRONMENT", "FIFTY", "FOOD & DRINK", "GOOD NEWS",
    "HOME & LIVING", "IMPACT", "LATINO VOICES", "MEDIA", "MONEY", "PARENTING", "POLITICS",
    "QUEER VOICES", "RELIGION", "SCIENCE", "SPORTS", "STYLE & BEAUTY", "TECH", "TRAVEL",
    "U.S. NEWS", "WEDDINGS", "WEIRD NEWS", "WELLNESS", "WOMEN", "WORLD NEWS",
}

CLEAN_COLUMNS = [
    "article_id", "link", "headline", "short_description", "raw_category", "category", "article_date",
]


def token_count(value: str) -> int:
    """Same function at training time and, in Lab 4, at serving time."""
    return len(value.split())


def clean_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the cleaning rules to raw rows (link, headline, short_description, category, date).

    Returns the cleaned rows and the number of rows each rule removed.
    """
    stats = {"rows_in": len(df)}
    df = df.copy()
    df["headline"] = df["headline"].fillna("").str.strip()
    df["short_description"] = df["short_description"].fillna("").str.strip()

    # Rule 1: no headline, nothing to classify.
    keep = df["headline"] != ""
    stats["dropped_empty_headline"] = int((~keep).sum())
    df = df[keep]

    # Rule 2: the same link is the same article scraped twice.
    before = len(df)
    df = df.drop_duplicates("link", keep="first")
    stats["dropped_duplicate_link"] = before - len(df)

    # Rule 3: identical headline AND description is a duplicate; the same headline with a
    # different description is a different article and stays.
    before = len(df)
    df = df.drop_duplicates(["headline", "short_description"], keep="first")
    stats["dropped_duplicate_text"] = before - len(df)

    df = df.assign(
        article_id=df["link"].map(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()),
        raw_category=df["category"],
        category=df["category"].map(lambda c: CATEGORY_MAP.get(c, c)),
        article_date=pd.to_datetime(df["date"]).dt.date,
    )[CLEAN_COLUMNS]

    stats["rows_out"] = len(df)
    return df, stats
