"""Monitoring features of one article, computed the same way at serving time and for the reference window.

The model sees raw text; these numbers summarise what it sees so that drift can be measured:
  headline_len_tokens, desc_len_tokens  length of the inputs (token_count from news_cleaning)
  has_description                       1 if the summary is not empty
  oov_rate                              share of words the model's vocabulary has never seen
"""

from __future__ import annotations

import re

from news_cleaning import token_count

FEATURE_COLUMNS = ["headline_len_tokens", "desc_len_tokens", "has_description", "oov_rate"]
WORD = re.compile(r"(?u)\b\w\w+\b")  # the default token pattern of scikit-learn's TfidfVectorizer


def model_vocabulary(model) -> set[str]:
    """Unigrams known to the TF-IDF step of the registered pipeline."""
    vocab = model.named_steps["tfidf"].vocabulary_
    return {term for term in vocab if " " not in term}


def article_features(headline: str, description: str, vocabulary: set[str]) -> dict:
    headline = (headline or "").strip()
    description = (description or "").strip()
    words = WORD.findall(f"{headline} {description}".lower())
    oov = sum(word not in vocabulary for word in words) / len(words) if words else 0.0
    return {
        "headline_len_tokens": token_count(headline),
        "desc_len_tokens": token_count(description),
        "has_description": int(token_count(description) > 0),
        "oov_rate": round(oov, 4),
    }


def model_text(headline: str, description: str) -> str:
    """The exact input string the Lab 2 model was trained on (see src/train.py)."""
    return f"{(headline or '').strip()} {(description or '').strip()}".strip()
