#!/usr/bin/env python3
"""
Probability calibration for the cyberbullying detector.

PROBLEM
-------
`confidence` is the raw `np.max(predict_proba)`. XGBoost is heavily
under-confident on short insults, so unambiguous toxicity scores ~0.44-0.66,
which sits below the 0.75 WARN floor in moderation_agent.POLICY. The
moderation engine then returns ALLOW on obvious abuse.

WHY TEMPERATURE SCALING
-----------------------
We fit a single scalar T and remap probabilities as p_cal ∝ p^(1/T).

  - Strictly monotone for any T > 0, so argmax(p) is UNCHANGED. Predicted
    classes cannot change, therefore accuracy / F1 cannot regress. Only the
    confidence magnitude moves. This is the key safety property.
  - Fits one parameter, so it cannot overfit the held-out split.
  - Model-agnostic: works off predict_proba, so it also serves the Extra
    Trees baseline. No margin/logit access required.

The fit is on the held-out test split (never seen during training) and
minimises negative log-likelihood, so T is derived from the model's actual
confidence distribution rather than guessed.

No retraining is required. Run:  python calibrate.py
"""

import json
import os
import sys

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss

from train_cyberbullying_model import CONFIG, build_hybrid_features, SentimentExtractor

CACHE = os.path.join(CONFIG["MODEL_DIR"], "_calib_cache.npz")
OUT = os.path.join(CONFIG["MODEL_DIR"], "calibration.json")


def apply_temperature(proba, T):
    """Remap probabilities by p^(1/T), renormalized. Monotone in T."""
    p = np.clip(np.asarray(proba, dtype=np.float64), 1e-12, 1.0)
    q = np.power(p, 1.0 / T)
    return q / q.sum(axis=1, keepdims=True)


def build_cache():
    """Reconstruct the exact training split and cache the held-out texts."""
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from train_cyberbullying_model import TextPreprocessor

    df = pd.read_csv(CONFIG["DATA_PATH"], encoding="utf-8")
    df = df.drop_duplicates(subset=["tweet_text"], keep="first")
    df = df.dropna(subset=["tweet_text", "cyberbullying_type"])
    df = df[df["tweet_text"].str.strip().astype(bool)]
    print(f"  After cleaning: {len(df)} rows")

    pre = TextPreprocessor()
    df["cleaned_text"] = pre.clean_batch(df["tweet_text"].tolist())
    df = df[df["cleaned_text"].str.strip().astype(bool)]
    print(f"  Preprocessed {len(df)} rows")

    le = LabelEncoder()
    df["label"] = le.fit_transform(df["cyberbullying_type"])
    _, X_test, _, y_test = train_test_split(
        df["cleaned_text"], df["label"],
        test_size=CONFIG["TEST_SIZE"],
        random_state=CONFIG["RANDOM_STATE"],
        stratify=df["label"],
    )

    os.makedirs(CONFIG["MODEL_DIR"], exist_ok=True)
    np.savez_compressed(
        CACHE,
        cleaned=np.array([str(t) for t in X_test.values], dtype=object),
        labels=np.array(y_test, dtype=np.int64),
    )
    print(f"  Cached {len(y_test)} held-out samples -> {CACHE}")


def reliability(conf, correct, bins=10):
    """Mean predicted confidence vs empirical accuracy per equal-width bin."""
    out = []
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf < hi if i < bins - 1 else conf <= hi)
        if m.sum():
            out.append((f"{lo:.1f}-{hi:.1f}", int(m.sum()),
                        float(conf[m].mean()), float(correct[m].mean())))
    return out


def main():
    if not os.path.exists(CACHE):
        print("[1/3] Building held-out cache (one-off, ~2 min)...")
        build_cache()
    else:
        print(f"[1/3] Using cached held-out split: {CACHE}")

    d = np.load(CACHE, allow_pickle=True)
    cleaned = np.array([str(t) for t in d["cleaned"]], dtype=object)
    y_true = d["labels"]

    vec = joblib.load(os.path.join(CONFIG["MODEL_DIR"], CONFIG["VECTORIZER_FILE"]))
    model = joblib.load(os.path.join(CONFIG["MODEL_DIR"], CONFIG["MODEL_FILE"]))
    print(f"[2/3] Scoring {len(y_true)} held-out samples...")

    X, _ = build_hybrid_features(cleaned, tfidf_vectorizer=vec,
                                 sentiment_extractor=SentimentExtractor(),
                                 fit_tfidf=False)
    proba = model.predict_proba(X)
    assert proba.shape[1] == len(model.classes_)

    correct = (proba.argmax(1) == y_true)
    acc_before = correct.mean()
    nll_before = log_loss(y_true, proba, labels=list(model.classes_))

    print("[3/3] Fitting temperature on held-out data...")
    res = minimize_scalar(
        lambda logT: log_loss(y_true, apply_temperature(proba, np.exp(logT)),
                              labels=list(model.classes_)),
        bounds=(np.log(0.05), np.log(100.0)), method="bounded",
    )
    T = float(np.exp(res.x))
    cal = apply_temperature(proba, T)
    nll_after = log_loss(y_true, cal, labels=list(model.classes_))
    acc_after = (cal.argmax(1) == y_true).mean()

    print("\n" + "=" * 68)
    print(f"  TEMPERATURE T = {T:.4f}")
    print(f"  NLL  {nll_before:.4f} -> {nll_after:.4f}  "
          f"({'improved' if nll_after < nll_before else 'WORSENED'})")
    print(f"  Acc  {acc_before:.4f} -> {acc_after:.4f}  (must be identical)")
    print(f"  Mean confidence {proba.max(1).mean():.4f} -> {cal.max(1).mean():.4f}")
    print("=" * 68)

    print("\n  Reliability before -> after (bin: n, conf, actual):")
    before = reliability(proba.max(1), correct)
    after = reliability(cal.max(1), correct)
    for (lab, n, c_b, a_b), (_, _, c_a, a_a) in zip(before, after):
        print(f"    {lab}  n={n:5d}   {c_b:.3f} -> {c_a:.3f}   (acc {a_a:.3f})")

    payload = {
        "method": "temperature_scaling",
        "temperature": T,
        "nll_before": float(nll_before),
        "nll_after": float(nll_after),
        "accuracy_before": float(acc_before),
        "accuracy_after": float(acc_after),
        "mean_conf_before": float(proba.max(1).mean()),
        "mean_conf_after": float(cal.max(1).mean()),
        "fitted_on": "held-out test split (20%, stratified, random_state=42)",
        "n_calibration_samples": int(len(y_true)),
        "model_type": type(model).__name__,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n  Saved -> {OUT}")
    return payload


if __name__ == "__main__":
    main()
