"""LLM baseline for the Lab 2 task: zero-shot category prediction, logged next to the Lab 2 baselines.

The LLM sees the same headline + description and the same 33 labels. It is scored with the same
metric (macro-F1) on a fixed random sample of the 2017 hold-out; the registered Lab 2 model (alias
champion) is scored on the very same sample, so the two numbers in MLflow are comparable.

    make llm-classify
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from llm_common import (
    CANONICAL_CATEGORIES,
    CATEGORY_MAP,
    LLM,
    file_hash,
    flat_params,
    load_config,
    prompt_text,
    run_tags,
    setup_mlflow,
)

LABELS = sorted(CANONICAL_CATEGORIES)
INVALID = "<invalid>"


def parse_label(text: str) -> str:
    """Map the model's reply to one of the 33 labels; anything else counts as a wrong answer."""
    clean = re.sub(r"[^A-Z0-9&.' ]", " ", text.upper())
    clean = re.sub(r"\s+", " ", clean).strip(" .")
    if clean in CANONICAL_CATEGORIES:
        return clean
    if clean in CATEGORY_MAP:
        return CATEGORY_MAP[clean]
    found = [label for label in LABELS if re.search(rf"\b{re.escape(label)}\b", clean)]
    return max(found, key=len) if found else INVALID


def score(y_true, y_pred) -> dict:
    labels = sorted(set(y_true))  # macro over classes present in the sample, as for the champion
    return {
        "sample_test_macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "sample_test_accuracy": float(accuracy_score(y_true, y_pred)),
    }


def test_sample(cfg: dict) -> pd.DataFrame:
    from train import load_clean, split_by_time

    df, _ = load_clean()
    test = split_by_time(df)["test"]
    return test.sample(n=cfg["classification"]["sample_size"], random_state=cfg["classification"]["sample_seed"])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--skip-champion", action="store_true", help="do not score the registered Lab 2 model")
    args = p.parse_args()
    setup_mlflow()
    cfg = load_config(args.overrides)
    tags = run_tags(cfg)

    sample = test_sample(cfg)
    template = prompt_text(cfg, "classify")
    llm = LLM(cfg["llm"])
    llm.check_model()

    replies = []
    for row in sample.itertuples():
        prompt = template.format(labels="\n".join(LABELS), headline=row.headline,
                                 description=row.short_description or "(none)")
        replies.append(llm.complete(prompt))
        if len(replies) % 25 == 0:
            print(f"{len(replies)}/{len(sample)} articles", flush=True)
    preds = [parse_label(r) for r in replies]

    metrics = score(sample["category"].tolist(), preds)
    metrics["invalid_label_rate"] = preds.count(INVALID) / len(preds)
    metrics.update(llm.stats.metrics("llm", cfg["llm"]["price_in_per_mtok"], cfg["llm"]["price_out_per_mtok"]))

    common = {"eval_rows": len(sample), "sample_seed": cfg["classification"]["sample_seed"],
              "sample_period": "2017 hold-out (test split of src/train.py)"}
    mlflow.set_experiment(cfg["eval"]["experiment_classify"])
    with mlflow.start_run(run_name=f"llm_zero_shot_{cfg['llm']['model'].split('/')[-1]}") as run:
        mlflow.set_tags({**tags, "model_type": "llm_zero_shot", "component": "llm_baseline"})
        mlflow.log_params({**common, **flat_params(cfg, ("llm",)),
                           "prompt_classify_file": cfg["prompts"]["classify"],
                           "prompt_classify_hash": file_hash(cfg["prompts"]["classify"]),
                           "retrieval": "off", "overrides": ";".join(args.overrides) or "none"})
        mlflow.log_metrics(metrics)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "predictions.csv"
            sample.assign(llm_reply=replies, llm_label=preds)[
                ["article_id", "headline", "category", "llm_reply", "llm_label"]
            ].to_csv(out, index=False)
            mlflow.log_artifact(str(out))
        mlflow.log_artifact(str(Path(__file__).resolve().parents[1] / cfg["prompts"]["classify"]),
                            artifact_path="prompts")
        llm_run = run.info.run_id

    champion = None
    if not args.skip_champion:
        try:
            model = mlflow.sklearn.load_model("models:/news-category-classifier@champion")
            champion = score(sample["category"].tolist(), list(model.predict(sample["text"])))
            with mlflow.start_run(run_name="tfidf_logreg_champion_on_llm_sample"):
                mlflow.set_tags({**tags, "model_type": "tfidf_logreg", "component": "llm_baseline_comparison",
                                 "compared_with": llm_run})
                mlflow.log_params({**common, "model_uri": "models:/news-category-classifier@champion"})
                mlflow.log_metrics(champion)
        except Exception as exc:  # the comparison is useful, not essential
            print(f"could not score the champion on the sample: {exc}", file=sys.stderr)

    m = metrics
    print("\n| model | sample macro-F1 | sample accuracy | invalid labels | p50 s | p95 s | tokens in / out |")
    print("|---|---|---|---|---|---|---|")
    print(f"| LLM zero-shot ({cfg['llm']['model']}) | {m['sample_test_macro_f1']:.4f} | "
          f"{m['sample_test_accuracy']:.4f} | {m['invalid_label_rate']:.3f} | {m['llm_latency_p50_s']:.2f} | "
          f"{m['llm_latency_p95_s']:.2f} | {m['llm_tokens_in']} / {m['llm_tokens_out']} |")
    if champion:
        print(f"| Lab 2 champion (TF-IDF + LogReg) | {champion['sample_test_macro_f1']:.4f} | "
              f"{champion['sample_test_accuracy']:.4f} | 0 | - | - | - |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
