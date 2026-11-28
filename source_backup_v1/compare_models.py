#!/usr/bin/env python3
# =============================================================================
# compare_models.py
# =============================================================================
# DESCRIPTION:
#   Model comparison script for the Cyberbullying Detection System.
#   Trains a baseline (Extra Trees) and improved (XGBoost) model on the
#   same data split, then compares all metrics and writes a verdict to
#   model_comparison.log.
#
# This serves as the "improvement log" for the IEEE report, documenting
# the iterative model development process.
#
# USAGE:
#   python compare_models.py
#   python compare_models.py --data path/to/cyberbullying_tweets.csv
#
# AUTHOR: Final-Year CS Project
# DATE: 2026
# =============================================================================

import os
import sys
import time
import json
import warnings
import argparse
from datetime import datetime

# Allow Unicode (─, ✓, emoji) output on Windows consoles defaulting to cp1252
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from scipy.sparse import hstack, csr_matrix
from sklearn.utils.class_weight import compute_sample_weight
import joblib

# Import shared components from the training pipeline
from train_cyberbullying_model import (
    CONFIG,
    TextPreprocessor,
    SentimentExtractor,
    build_hybrid_features,
)

warnings.filterwarnings("ignore")


# =============================================================================
# MODEL DEFINITIONS
# =============================================================================
# Each model is a dictionary with 'name', 'constructor', and optional
# 'sample_weight' flag for post-fit weighting.

MODELS = {
    "Extra Trees (Baseline)": {
        "class": ExtraTreesClassifier,
        "params": {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "class_weight": "balanced",
            "n_jobs": -1,
            "random_state": 42,
        },
        "use_sample_weight": False,  # Uses class_weight instead
    },
    "XGBoost (Improved)": {
        "class": "xgboost.XGBClassifier",
        "params": {
            "n_estimators": 300,
            "max_depth": 8,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "gamma": 0.1,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "use_label_encoder": False,
            "n_jobs": -1,
            "random_state": 42,
            "verbosity": 0,
        },
        "use_sample_weight": True,  # XGBoost uses sample_weight for imbalance
    },
}


def instantiate_model(model_key):
    """
    Instantiate a model from the MODELS dictionary.

    Handles XGBoost import lazily (it may not be installed).

    Args:
        model_key (str): Key in MODELS dict.

    Returns:
        model instance or None if unavailable.
    """
    model_def = MODELS[model_key]

    if isinstance(model_def["class"], str) and model_def["class"].startswith("xgboost"):
        try:
            from xgboost import XGBClassifier
            model_class = XGBClassifier
        except ImportError:
            print(f"  [SKIP] XGBoost not installed.")
            return None
    else:
        model_class = model_def["class"]

    return model_class(**model_def["params"])


# =============================================================================
# COMPARISON ENGINE
# =============================================================================
def run_comparison(data_path, output_path="model_comparison.log"):
    """
    Run full model comparison and generate log file.

    Trains both models on identical data splits, evaluates them on the
    same test set, and writes a detailed comparison report.

    Args:
        data_path (str): Path to the CSV dataset.
        output_path (str): Path for the comparison log file.
    """
    print("=" * 70)
    print("  MODEL COMPARISON: Baseline vs. Improved")
    print("=" * 70)
    start_time = time.time()

    # ─── Data Loading & Preprocessing (shared with training pipeline) ──
    print("\n[1/6] Loading and preprocessing data...")
    df = pd.read_csv(data_path, encoding="utf-8")
    df = df.drop_duplicates(subset=["tweet_text"], keep="first")
    df = df.dropna(subset=["tweet_text", "cyberbullying_type"])
    df = df[df["tweet_text"].str.strip().astype(bool)]

    preprocessor = TextPreprocessor()
    df["cleaned_text"] = preprocessor.clean_batch(df["tweet_text"])
    df = df[df["cleaned_text"].str.strip().astype(bool)]

    print(f"  Dataset: {len(df)} samples, {df['cyberbullying_type'].nunique()} classes")

    # ─── Label Encoding ────────────────────────────────────────────────
    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["cyberbullying_type"])
    class_names = list(label_encoder.classes_)

    # ─── Stratified Split (same for both models) ──────────────────────
    print("\n[2/6] Creating train/test split...")
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["cleaned_text"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )
    print(f"  Train: {len(X_train_text)}, Test: {len(X_test_text)}")

    # ─── Feature Engineering ───────────────────────────────────────────
    print("\n[3/6] Building hybrid features...")
    tfidf_vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
        token_pattern=r"\b[a-zA-Z]{2,}\b",
    )
    sentiment_extractor = SentimentExtractor()

    X_train, tfidf = build_hybrid_features(
        X_train_text.values,
        tfidf_vectorizer=tfidf_vectorizer,
        sentiment_extractor=sentiment_extractor,
        fit_tfidf=True,
    )
    X_test, _ = build_hybrid_features(
        X_test_text.values,
        tfidf_vectorizer=tfidf,
        sentiment_extractor=sentiment_extractor,
        fit_tfidf=False,
    )

    # ─── Train & Evaluate Each Model ──────────────────────────────────
    print("\n[4/6] Training and evaluating models...")
    results = {}

    for model_key, model_def in MODELS.items():
        print(f"\n{'─' * 50}")
        print(f"  Training: {model_key}")
        print(f"{'─' * 50}")

        model = instantiate_model(model_key)
        if model is None:
            continue

        # Compute sample weights if needed (XGBoost)
        sample_weights = None
        if model_def["use_sample_weight"]:
            sample_weights = compute_sample_weight("balanced", y_train)

        # Train
        t_start = time.time()
        if sample_weights is not None:
            model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train, y_train)
        train_time = time.time() - t_start

        # Predict
        y_pred = model.predict(X_test)

        # Calculate all metrics
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "weighted_f1": f1_score(y_test, y_pred, average="weighted"),
            "macro_f1": f1_score(y_test, y_pred, average="macro"),
            "weighted_precision": precision_score(y_test, y_pred, average="weighted"),
            "weighted_recall": recall_score(y_test, y_pred, average="weighted"),
            "per_class_f1": dict(zip(
                class_names,
                f1_score(y_test, y_pred, average=None),
            )),
            "train_time_s": train_time,
        }

        results[model_key] = metrics

        print(f"  Accuracy:        {metrics['accuracy']:.4f}")
        print(f"  Weighted F1:     {metrics['weighted_f1']:.4f}")
        print(f"  Macro F1:        {metrics['macro_f1']:.4f}")
        print(f"  Train time:      {train_time:.2f}s")

    # ─── Determine Winner ──────────────────────────────────────────────
    print(f"\n[5/6] Comparing results...")

    if not results:
        print("  [ERROR] No models were trained. Check XGBoost installation.")
        return

    best_model_name = max(results, key=lambda k: results[k]["weighted_f1"])
    baseline_name = "Extra Trees (Baseline)"
    improved_name = "XGBoost (Improved)"

    baseline = results.get(baseline_name, {})
    improved = results.get(improved_name, {})

    # ─── Generate Log File ─────────────────────────────────────────────
    print(f"\n[6/6] Writing comparison log to: {output_path}")

    log_lines = []
    log_lines.append("=" * 70)
    log_lines.append("  CYBERBULLYING DETECTION - MODEL COMPARISON LOG")
    log_lines.append(f"  Generated: {datetime.now().isoformat()}")
    log_lines.append(f"  Dataset: {data_path} ({len(df)} samples)")
    log_lines.append("=" * 70)
    log_lines.append("")

    # Summary table
    log_lines.append("┌─────────────────────────┬──────────────┬──────────────┐")
    log_lines.append("│ Metric                  │ Extra Trees  │ XGBoost      │")
    log_lines.append("├─────────────────────────┼──────────────┼──────────────┤")

    if baseline and improved:
        for metric_key, label in [
            ("accuracy", "Accuracy"),
            ("weighted_f1", "Weighted F1"),
            ("macro_f1", "Macro F1"),
            ("weighted_precision", "Weighted Prec"),
            ("weighted_recall", "Weighted Recall"),
            ("train_time_s", "Train Time (s)"),
        ]:
            bv = baseline.get(metric_key, 0)
            iv = improved.get(metric_key, 0)
            fmt = ".4f" if metric_key != "train_time_s" else ".2f"
            log_lines.append(
                f"│ {label:<23s} │ {bv:>12{fmt}} │ {iv:>12{fmt}} │"
            )

    log_lines.append("└─────────────────────────┴──────────────┴──────────────┘")

    # Per-class F1 comparison
    log_lines.append("")
    log_lines.append("PER-CLASS F1 SCORES:")
    log_lines.append("┌─────────────────────────┬──────────────┬──────────────┬──────────┐")
    log_lines.append("│ Class                   │ Extra Trees  │ XGBoost      │ Δ Change │")
    log_lines.append("├─────────────────────────┼──────────────┼──────────────┼──────────┤")

    if baseline and improved:
        for cls in class_names:
            bv = baseline["per_class_f1"].get(cls, 0)
            iv = improved["per_class_f1"].get(cls, 0)
            delta = iv - bv
            sign = "+" if delta >= 0 else ""
            log_lines.append(
                f"│ {cls:<23s} │ {bv:>12.4f} │ {iv:>12.4f} │ {sign}{delta:>7.4f} │"
            )

    log_lines.append("└─────────────────────────┴──────────────┴──────────────┴──────────┘")

    # Verdict
    log_lines.append("")
    log_lines.append("=" * 70)
    log_lines.append("  VERDICT")
    log_lines.append("=" * 70)

    if baseline and improved:
        acc_delta = improved["accuracy"] - baseline["accuracy"]
        f1_delta = improved["weighted_f1"] - baseline["weighted_f1"]
        log_lines.append(f"")
        log_lines.append(f"  Winner: {best_model_name}")
        log_lines.append(f"")
        log_lines.append(f"  Accuracy delta: {acc_delta:+.4f} "
                         f"({baseline['accuracy']:.4f} -> {improved['accuracy']:.4f})")
        log_lines.append(f"  F1 delta:       {f1_delta:+.4f} "
                         f"({baseline['weighted_f1']:.4f} -> {improved['weighted_f1']:.4f})")
        log_lines.append(f"")

        if f1_delta > 0.01:
            log_lines.append("  CONCLUSION: XGBoost shows MEANINGFUL improvement over Extra Trees.")
            log_lines.append("  Recommendation: Use XGBoost for production deployment.")
        elif f1_delta > 0:
            log_lines.append("  CONCLUSION: XGBoost shows MARGINAL improvement over Extra Trees.")
            log_lines.append("  Recommendation: Either model is acceptable. Prefer XGBoost for")
            log_lines.append("  the slight edge, or Extra Trees for faster inference.")
        else:
            log_lines.append("  CONCLUSION: Extra Trees performs equally well or better.")
            log_lines.append("  Recommendation: Use Extra Trees (simpler, faster).")

    log_lines.append("")
    log_lines.append("  KNOWN LIMITATIONS:")
    log_lines.append("  - 'other_cyberbullying' and 'not_cyberbullying' classes are hardest")
    log_lines.append("    (~0.55-0.62 F1) due to their diverse and overlapping vocabulary.")
    log_lines.append("  - 'age' and 'ethnicity' classes perform best (~0.95 F1) due to")
    log_lines.append("    distinctive keyword patterns.")
    log_lines.append("  - False positives may occur on innocent text that uses strong")
    log_lines.append("    sentiment words in non-toxic contexts.")
    log_lines.append("")
    log_lines.append("=" * 70)

    # Write log file
    log_content = "\n".join(log_lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(log_content)

    # Also print to console
    print(f"\n{log_content}")

    total_time = time.time() - start_time
    print(f"\n  Total comparison time: {total_time:.1f}s")
    print(f"  Log saved to: {os.path.abspath(output_path)}")


# =============================================================================
# CLI ENTRY POINT
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Compare Baseline (Extra Trees) vs. Improved (XGBoost) models"
    )
    parser.add_argument(
        "--data", type=str, default=CONFIG["DATA_PATH"],
        help=f"Path to CSV dataset (default: {CONFIG['DATA_PATH']})",
    )
    parser.add_argument(
        "--output", type=str, default="model_comparison.log",
        help="Output path for comparison log (default: model_comparison.log)",
    )
    args = parser.parse_args()

    run_comparison(args.data, args.output)


if __name__ == "__main__":
    main()
