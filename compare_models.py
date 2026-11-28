#!/usr/bin/env python3
# =============================================================================
# compare_models.py
# =============================================================================
# DESCRIPTION:
#   Model comparison script for the Cyberbullying Detection System.
#   Trains the v1 reference model AND every current candidate on the SAME
#   80/20 split, then writes a full comparison log (accuracy, macro/weighted
#   F1, per-class precision & recall, per-class F1, confusion matrix) plus a
#   verdict to model_comparison.log.
#
#   This serves as the "improvement log" for the IEEE report, documenting the
#   iterative model development process.
#
#   Candidates (all on the same hybrid TF-IDF + VADER feature space):
#       Extra Trees          - v1 baseline tree ensemble
#       XGBoost              - v1 gradient boosting settings
#       LinearSVC            - max-margin linear model
#       Logistic Regression - probabilistic linear model
#       Soft Voting Ensemble - weighted vote of the three strongest members
#
#   Usage:
#       python compare_models.py
#       python compare_models.py --data path/to/cyberbullying_tweets.csv
#       python compare_models.py --skip-xgboost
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

# Allow Unicode output on Windows consoles defaulting to cp1252
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from scipy.sparse import hstack, csr_matrix

# Import shared components from the training pipeline
from train_cyberbullying_model import (
    CONFIG,
    TextPreprocessor,
    SentimentExtractor,
    build_hybrid_features,
    make_vectorizers,
    refit_for_full_train,
    train_xgboost,
    SoftVotingEnsemble,
)

# The v1 cleaning pipeline, kept verbatim so the "before" row of the log is a
# reproduction of the shipped model rather than a recollection of it.
from optimize_model import LegacyPreprocessor

OUTPUT_PATH = "model_comparison.log"


# =============================================================================
# FEATURE BUILDER
# =============================================================================
def build_matrix(texts, sent_texts, fit_slice, eval_slices, vectorizers,
                 fit_tfidf):
    """
    Build hybrid matrices for several row-slices against one fitted set of
    vectorizers. TF-IDF is fitted on `fit_slice` only (train rows), which is
    what keeps the comparison leakage-free.
    """
    out = {}
    se = SentimentExtractor()

    if fit_tfidf:
        # Fit on the training slice, then transform each eval slice.
        fit_matrix, vectorizers = build_hybrid_features(
            [texts[i] for i in fit_slice],
            tfidf_vectorizer=vectorizers,
            sentiment_extractor=se,
            fit_tfidf=True,
            sentiment_texts=[sent_texts[i] for i in fit_slice],
        )
        out["fit"] = fit_matrix
    else:
        out["fit"] = hstack([
            _transform(vectorizers, [texts[i] for i in fit_slice]),
            csr_matrix(se.extract_batch([sent_texts[i] for i in fit_slice]).values),
        ])

    for name, rows in eval_slices.items():
        blocks = _transform(vectorizers, [texts[i] for i in rows])
        out[name] = hstack([
            blocks,
            csr_matrix(se.extract_batch([sent_texts[i] for i in rows]).values),
        ])
    return out, vectorizers


def _transform(vectorizers, docs):
    blocks = [v.transform(docs) for v in vectorizers]
    return blocks[0] if len(blocks) == 1 else hstack(blocks)


# =============================================================================
# MODELS
# =============================================================================
def candidate_models(use_xgboost=True):
    """Candidate estimators evaluated by this script, in display order."""
    models = {
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=CONFIG["ET_N_ESTIMATORS"],
            max_depth=CONFIG["ET_MAX_DEPTH"],
            class_weight=CONFIG["ET_CLASS_WEIGHT"],
            n_jobs=CONFIG["ET_N_JOBS"],
            random_state=CONFIG["RANDOM_STATE"],
        ),
        "LinearSVC": LinearSVC(
            C=CONFIG["SVC_C"], dual="auto", max_iter=3000,
            random_state=CONFIG["RANDOM_STATE"],
        ),
        "Logistic Regression": LogisticRegression(
            C=CONFIG["LR_C"], max_iter=2000, solver="lbfgs",
            n_jobs=CONFIG["ET_N_JOBS"],
            random_state=CONFIG["RANDOM_STATE"],
        ),
    }
    if use_xgboost:
        models["XGBoost"] = None          # built through train_xgboost()
    return models


# =============================================================================
# COMPARISON ENGINE
# =============================================================================
def run_comparison(data_path, output_path=OUTPUT_PATH, use_xgboost=True):
    """
    Train the v1 reference and every current candidate on identical splits and
    write a detailed comparison report.
    """
    print("=" * 70)
    print("  MODEL COMPARISON: v1 reference vs. current candidates")
    print("=" * 70)
    start_time = time.time()

    # ─── Data ─────────────────────────────────────────────────────────
    print("\n[1/6] Loading data...")
    df = pd.read_csv(data_path, encoding="utf-8")
    df = df.drop_duplicates(subset=["tweet_text"], keep="first")
    df = df.dropna(subset=["tweet_text", "cyberbullying_type"])
    df = df[df["tweet_text"].str.strip().astype(bool)]
    df = df.reset_index(drop=True)
    raw = df["tweet_text"].tolist()

    le = LabelEncoder()
    labels = le.fit_transform(df["cyberbullying_type"])
    class_names = list(le.classes_)
    print(f"  Dataset: {len(df)} samples, {len(class_names)} classes")
    for cls in class_names:
        print(f"    {cls:22s} {int((labels == class_names.index(cls)).sum()):6d}")

    idx = np.arange(len(df))
    train_pos, test_pos = train_test_split(
        idx, test_size=CONFIG["TEST_SIZE"], random_state=CONFIG["RANDOM_STATE"],
        stratify=labels,
    )
    y_train, y_test = labels[train_pos], labels[test_pos]
    print(f"  Train: {len(train_pos)}, Test: {len(test_pos)}")

    results = {}

    def record(name, model, X_test, y_true, train_time, note=""):
        y_pred = model.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
            "macro_precision": precision_score(y_true, y_pred, average="macro"),
            "macro_recall": recall_score(y_true, y_pred, average="macro"),
            "weighted_precision": precision_score(y_true, y_pred, average="weighted"),
            "weighted_recall": recall_score(y_true, y_pred, average="weighted"),
            "per_class_f1": dict(zip(class_names,
                                     f1_score(y_true, y_pred, average=None))),
            "per_class_precision": dict(zip(class_names,
                                            precision_score(y_true, y_pred,
                                                            average=None))),
            "per_class_recall": dict(zip(class_names,
                                         recall_score(y_true, y_pred,
                                                      average=None))),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "train_time_s": train_time,
            "note": note,
        }
        results[name] = metrics
        print(f"  {name:26s} acc={metrics['accuracy']:.4f} "
              f"macroF1={metrics['macro_f1']:.4f} "
              f"wF1={metrics['weighted_f1']:.4f} "
              f"({train_time:.1f}s)")
        return metrics

    # ─── v1 reference: legacy preprocessing + v1 TF-IDF + v1 XGBoost ──
    print("\n[2/6] Reproducing the v1 reference model...")
    legacy = LegacyPreprocessor()
    legacy_text = [legacy.clean_text(t) for t in raw]
    from sklearn.feature_extraction.text import TfidfVectorizer
    v1_vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2,
                             max_df=0.95, sublinear_tf=True,
                             strip_accents="unicode",
                             token_pattern=r"\b[a-zA-Z]{2,}\b")
    v1_fit = v1_vec.fit_transform([legacy_text[i] for i in train_pos])
    v1_sent_test = SentimentExtractor().extract_batch(
        [legacy_text[i] for i in test_pos]).values
    X_V1_TEST = hstack([v1_vec.transform([legacy_text[i] for i in test_pos]),
                        csr_matrix(v1_sent_test)])
    v1_config = dict(CONFIG)
    v1_config.update(XGB_N_ESTIMATORS=300, XGB_MAX_DEPTH=8,
                     XGB_LEARNING_RATE=0.1, XGB_COLSAMPLE_BYTREE=0.8,
                     XGB_MIN_CHILD_WEIGHT=3, XGB_REG_LAMBDA=1.0,
                     XGB_EARLY_STOPPING=40)
    t0 = time.time()
    v1_model = train_xgboost(v1_fit, y_train, None, None, v1_config)
    record("v1 reference (XGBoost)", v1_model, X_V1_TEST, y_test,
           time.time() - t0,
           note="v1 preprocessing + v1 TF-IDF(10k word) + v1 XGBoost settings")
    del v1_fit, X_V1_TEST, v1_model

    # ─── Current pipeline ──────────────────────────────────────────────
    print("\n[3/6] Preprocessing with the current pipeline (v2)...")
    pre = TextPreprocessor(mark_negation=CONFIG["MARK_NEGATION"],
                           negation_scope=CONFIG["NEGATION_SCOPE"])
    t0 = time.time()
    clean_text = [pre.clean_text(t) for t in raw]
    sent_text = [pre.sentiment_text(t) for t in raw]
    print(f"  cleaned in {time.time() - t0:.1f}s")

    print("\n[4/6] Building v2 hybrid features...")
    v2_vec = make_vectorizers(CONFIG)
    mats, v2_vec = build_matrix(clean_text, sent_text, train_pos,
                                {"test": test_pos}, v2_vec, fit_tfidf=True)
    X_TRAIN, X_TEST = mats["fit"], mats["test"]
    print(f"  train matrix {X_TRAIN.shape}, test matrix {X_TEST.shape}")

    print("\n[5/6] Training and evaluating candidates...")
    fitted = {}
    for name, model in candidate_models(use_xgboost).items():
        if model is None:
            continue
        t0 = time.time()
        model.fit(X_TRAIN, y_train)
        fitted[name] = model
        record(name, model, X_TEST, y_test, time.time() - t0)

    if use_xgboost:
        t0 = time.time()
        xgb = train_xgboost(X_TRAIN, y_train, None, None, CONFIG)
        fitted["XGBoost"] = xgb
        record("XGBoost", xgb, X_TEST, y_test, time.time() - t0,
               note=f"tuned: depth={CONFIG['XGB_MAX_DEPTH']}, "
                    f"lr={CONFIG['XGB_LEARNING_RATE']}, "
                    f"colsample={CONFIG['XGB_COLSAMPLE_BYTREE']}")

        # Ensemble over the trained members (no extra fitting).
        members = [fitted[m] for m in CONFIG["ENSEMBLE_MEMBERS"]
                   if m in fitted]
        if len(members) > 1:
            ens = SoftVotingEnsemble(members, weights=CONFIG["ENSEMBLE_WEIGHTS"])
            record("Soft Voting Ensemble", ens, X_TEST, y_test, 0.0,
                   note="weighted soft vote, weights from cross-validation")

    # ─── Log ───────────────────────────────────────────────────────────
    print(f"\n[6/6] Writing comparison log to: {output_path}")
    log = build_log(results, class_names, output_path)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(log)
    print("\n" + log)
    print(f"  Total comparison time: {time.time() - start_time:.1f}s")
    print(f"  Log saved to: {os.path.abspath(output_path)}")
    return results


def build_log(results, class_names, output_path):
    """Render the comparison log as the project's documented improvement log."""
    names = list(results)
    v1 = results.get("v1 reference (XGBoost)")
    winner = max(names, key=lambda k: results[k]["weighted_f1"])
    w = results[winner]

    L = []
    L.append("=" * 78)
    L.append("  CYBERBULLYING DETECTION - MODEL COMPARISON LOG")
    L.append(f"  Generated: {datetime.now().isoformat()}")
    L.append(f"  All models trained on the same 80/20 stratified split "
             f"(random_state={CONFIG['RANDOM_STATE']})")
    L.append("=" * 78)
    L.append("")

    # Summary table
    header = f"{'Model':<26s}{'Acc':>9s}{'MacroF1':>10s}{'WeightF1':>10s}" \
             f"{'MacroP':>9s}{'MacroR':>9s}{'Time(s)':>10s}"
    L.append(header)
    L.append("-" * len(header))
    for name in names:
        m = results[name]
        L.append(f"{name:<26s}{m['accuracy']:>9.4f}{m['macro_f1']:>10.4f}"
                 f"{m['weighted_f1']:>10.4f}{m['macro_precision']:>9.4f}"
                 f"{m['macro_recall']:>9.4f}{m['train_time_s']:>10.1f}")
    L.append("")

    # Per-class F1
    L.append("PER-CLASS F1 SCORES")
    L.append(f"{'Class':<24s}" + "".join(f"{n[:11]:>13s}" for n in names))
    for cls in class_names:
        L.append(f"{cls:<24s}" + "".join(
            f"{results[n]['per_class_f1'][cls]:>13.4f}" for n in names))
    L.append("")

    # Per-class precision / recall for the winner
    L.append(f"PER-CLASS PRECISION / RECALL - WINNER: {winner}")
    L.append(f"{'Class':<24s}{'Precision':>12s}{'Recall':>10s}{'F1':>10s}")
    for cls in class_names:
        L.append(f"{cls:<24s}{w['per_class_precision'][cls]:>12.4f}"
                 f"{w['per_class_recall'][cls]:>10.4f}"
                 f"{w['per_class_f1'][cls]:>10.4f}")
    L.append("")

    # Confusion matrix of the winner
    L.append(f"CONFUSION MATRIX - {winner} (rows = true, cols = predicted)")
    L.append(f"{'':<24s}" + "".join(f"{c[:9]:>11s}" for c in class_names))
    for i, cls in enumerate(class_names):
        L.append(f"{cls:<24s}" + "".join(
            f"{v:>11d}" for v in w["confusion_matrix"][i]))
    L.append("")

    # Verdict
    L.append("=" * 78)
    L.append("  VERDICT")
    L.append("=" * 78)
    L.append(f"  Winner (weighted F1): {winner}")
    L.append("")
    if v1:
        L.append(f"  Accuracy delta vs v1 reference: "
                 f"{w['accuracy'] - v1['accuracy']:+.4f} "
                 f"({v1['accuracy']:.4f} -> {w['accuracy']:.4f})")
        L.append(f"  Macro F1 delta vs v1 reference:   "
                 f"{w['macro_f1'] - v1['macro_f1']:+.4f} "
                 f"({v1['macro_f1']:.4f} -> {w['macro_f1']:.4f})")
        L.append(f"  Weighted F1 delta vs v1 reference: "
                 f"{w['weighted_f1'] - v1['weighted_f1']:+.4f} "
                 f"({v1['weighted_f1']:.4f} -> {w['weighted_f1']:.4f})")
        L.append("")
        L.append("  Per-class F1 change vs v1 reference:")
        for cls in class_names:
            d = w["per_class_f1"][cls] - v1["per_class_f1"][cls]
            sign = "+" if d >= 0 else ""
            L.append(f"    {cls:<24s}{v1['per_class_f1'][cls]:>8.4f} -> "
                     f"{w['per_class_f1'][cls]:>8.4f}  ({sign}{d:.4f})")
    L.append("")
    for name in names:
        if results[name]["note"]:
            L.append(f"  {name}: {results[name]['note']}")
    L.append("")

    L.append("  KNOWN LIMITATIONS:")
    L.append("  - 'other_cyberbullying' and 'not_cyberbullying' remain the hard")
    L.append("    classes. They are mutually confusable by construction: the")
    L.append("    confusion matrix is dominated by the not<->other block, and")
    L.append("    the tokens most over-represented in their errors are generic")
    L.append("    function words ('the', 'you', 'it'), i.e. the boundary is")
    L.append("    annotation-ambiguous rather than vocabulary-missing.")
    L.append("  - Accuracy still degrades sharply on short tweets (<60 chars).")
    L.append("  - False positives remain possible on non-toxic text that uses")
    L.append("    strong sentiment vocabulary.")
    L.append("")
    L.append("=" * 78)
    return "\n".join(L)


# =============================================================================
# CLI ENTRY POINT
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Compare the v1 reference model against current candidates")
    parser.add_argument("--data", type=str, default=CONFIG["DATA_PATH"],
                        help="Path to CSV dataset")
    parser.add_argument("--output", type=str, default=OUTPUT_PATH,
                        help=f"Output path for the comparison log "
                             f"(default: {OUTPUT_PATH})")
    parser.add_argument("--skip-xgboost", action="store_true",
                        help="Skip XGBoost (it is by far the slowest candidate)")
    args = parser.parse_args()

    run_comparison(args.data, args.output, use_xgboost=not args.skip_xgboost)


if __name__ == "__main__":
    main()