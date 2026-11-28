#!/usr/bin/env python3
# =============================================================================
# optimize_model.py
# =============================================================================
# DESCRIPTION:
#   Targeted optimization harness for the EXISTING cyberbullying model.
#   It does NOT change the project architecture: it reuses the dataset, the
#   preprocessing classes and the feature builder from
#   train_cyberbullying_model.py, and only measures candidate configurations
#   so that the winner can be written back into CONFIG.
#
#   Protocol (leakage-safe):
#       1. The 20% stratified test split (random_state=42) is reserved and
#          NEVER used for tuning. It is touched exactly once, by `final`.
#       2. All tuning (TF-IDF search, XGBoost CV, ensemble weights) runs on
#          the remaining 80% "dev" split with cross-validation.
#       3. `cache` preprocesses the corpus ONCE (POS tagging is the
#          bottleneck, ~11 min) and stores the cleaned variants on disk so
#          that feature/classifier search costs seconds per configuration.
#
# STAGES
#   python optimize_model.py cache        # one-off preprocessing pass
#   python optimize_model.py features     # TF-IDF configuration search
#   python optimize_model.py models       # classifier + XGBoost CV + ensemble
#   python optimize_model.py errors       # misclassification pattern analysis
#   python optimize_model.py final        # train winner, score held-out test
#   python optimize_model.py all
#
# ARTIFACTS
#   artifacts/_opt_cache.npz      preprocessing cache (regenerable)
#   artifacts/_opt_results.json    measured results of every experiment
#
# AUTHOR: Final-Year CS Project
# DATE: 2026
# =============================================================================

import os
import re
import sys
import json
import time
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_auc_score, log_loss,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.calibration import CalibratedClassifierCV
import joblib

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from train_cyberbullying_model import (
    CONFIG,
    TextPreprocessor,
    SentimentExtractor,
    build_hybrid_features,
    make_vectorizers,
    CLASS_LABELS,
)

CACHE_PATH = os.path.join(CONFIG["MODEL_DIR"], "_opt_cache.npz")
RESULTS_PATH = os.path.join(CONFIG["MODEL_DIR"], "_opt_results.json")
N_FOLDS = 5

# LabelEncoder sorts classes alphabetically, so integer label k maps to
# ENCODER_CLASSES[k]. CLASS_LABELS in the training module is in the dataset's
# own (unsorted) order, so it must NOT be used to index label ids.
ENCODER_CLASSES = sorted(CLASS_LABELS)

# -----------------------------------------------------------------------------
# LegacyPreprocessor: verbatim copy of the v1 pipeline, kept so that the
# improvement is measured against the exact code that produced the shipped
# 0.8460 model instead of against a recollection of it.
# -----------------------------------------------------------------------------
class LegacyPreprocessor:
    def __init__(self):
        self.lemmatizer = __import__("nltk").stem.WordNetLemmatizer()
        self._re_url = re.compile(r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]"
                                  r"|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+",
                                  re.IGNORECASE)
        self._re_mention = re.compile(r"@\w+")
        self._re_non_alpha = re.compile(r"[^a-zA-Z\s]")
        self._re_whitespace = re.compile(r"\s+")

    def _pos(self, tag):
        from nltk.corpus import wordnet
        if tag.startswith("J"):
            return wordnet.ADJ
        if tag.startswith("V"):
            return wordnet.VERB
        if tag.startswith("N"):
            return wordnet.NOUN
        if tag.startswith("R"):
            return wordnet.ADV
        return wordnet.NOUN

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = self._re_url.sub("", text)
        text = self._re_mention.sub("", text)
        text = re.sub(r"#", "", text)
        text = self._re_non_alpha.sub(" ", text)
        text = self._re_whitespace.sub(" ", text).strip()
        try:
            import nltk
            tokens = text.split()
            pos = nltk.pos_tag(tokens)
            text = " ".join(self.lemmatizer.lemmatize(t, self._pos(p))
                            for t, p in pos)
        except Exception:
            text = " ".join(self.lemmatizer.lemmatize(t) for t in text.split())
        return text

    def clean_batch(self, texts):
        return [self.clean_text(t) for t in texts]


def clean_batch(self, texts):
        return [self.clean_text(t) for t in texts]


# =============================================================================
# STAGE 1: CACHE
# =============================================================================
# POS tagging is the bottleneck (~85 docs/sec single-threaded, so a full pass
# is ~9 minutes). The three cleaning passes below are independent, so they run
# in a process pool; this is a dev-loop optimisation only and does not touch
# the preprocessing logic itself.
_WORKER_PREPROC = {}


def _init_worker(kind):
    if kind == "legacy":
        _WORKER_PREPROC["p"] = LegacyPreprocessor()
    elif kind == "neg":
        _WORKER_PREPROC["p"] = TextPreprocessor(
            mark_negation=True, negation_scope=CONFIG["NEGATION_SCOPE"])
    else:
        _WORKER_PREPROC["p"] = TextPreprocessor(mark_negation=False)


def _clean_chunk(texts):
    pre = _WORKER_PREPROC["p"]
    return [pre.clean_text(t) for t in texts]


def clean_parallel(kind, raw, workers=4, chunk=256):
    """Run `clean_text` over the corpus using a process pool."""
    import multiprocessing as mp
    chunks = [raw[i:i + chunk] for i in range(0, len(raw), chunk)]
    with mp.Pool(workers, initializer=_init_worker, initargs=(kind,)) as pool:
        out = pool.map(_clean_chunk, chunks, chunksize=1)
    return [t for c in out for t in c]


def load_dataset():
    """Load + dedupe exactly as the training pipeline does."""
    df = pd.read_csv(CONFIG["DATA_PATH"], encoding="utf-8")
    df = df.drop_duplicates(subset=["tweet_text"], keep="first")
    df = df.dropna(subset=["tweet_text", "cyberbullying_type"])
    df = df[df["tweet_text"].str.strip().astype(bool)]
    return df.reset_index(drop=True)


def stage_cache(force=False):
    """
    Preprocess the corpus once and cache three text variants:
        legacy  : v1 pipeline (baseline reproduction)
        clean   : v2 pipeline WITHOUT negation marking
        neg     : v2 pipeline WITH negation-scope marking
        sent    : lightly-normalized raw text handed to VADER
    """
    if os.path.exists(CACHE_PATH) and not force:
        print(f"Cache already present: {CACHE_PATH} (use --force to rebuild)")
        return

    df = load_dataset()
    print(f"Corpus: {len(df)} tweets")
    raw = df["tweet_text"].tolist()

    # Sentiment view is cheap (no POS tagging) - do it first.
    pre_v2 = TextPreprocessor()
    t0 = time.time()
    sent = [pre_v2.sentiment_text(s) for s in raw]
    print(f"  sentiment view: {time.time() - t0:.1f}s")

    t0 = time.time()
    legacy_clean = clean_parallel("legacy", raw)
    print(f"  legacy clean  : {time.time() - t0:.1f}s")

    t0 = time.time()
    clean = clean_parallel("clean", raw)
    print(f"  v2 clean      : {time.time() - t0:.1f}s")

    t0 = time.time()
    neg = clean_parallel("neg", raw)
    print(f"  v2 + negation : {time.time() - t0:.1f}s")

    le = LabelEncoder()
    labels = le.fit_transform(df["cyberbullying_type"])

    os.makedirs(CONFIG["MODEL_DIR"], exist_ok=True)
    np.savez_compressed(
        CACHE_PATH,
        legacy=np.array(legacy_clean, dtype=object),
        clean=np.array(clean, dtype=object),
        neg=np.array(neg, dtype=object),
        sent=np.array(sent, dtype=object),
        labels=np.array(labels, dtype=np.int64),
    )
    print(f"  saved -> {CACHE_PATH} "
          f"({os.path.getsize(CACHE_PATH) / 1e6:.1f} MB)")

    # Sanity: show what actually changed on a few rows.
    for i in (0, 5, 17):
        print(f"\n  RAW     {raw[i][:110]}")
        print(f"  LEGACY  {legacy_clean[i][:110]}")
        print(f"  V2      {clean[i][:110]}")
        print(f"  V2+NEG  {neg[i][:110]}")


def load_cache():
    if not os.path.exists(CACHE_PATH):
        sys.exit("No cache. Run: python optimize_model.py cache")
    d = np.load(CACHE_PATH, allow_pickle=True)
    return {k: np.array(d[k], dtype=object) if d[k].dtype == object else d[k]
            for k in d.files}


def get_split(labels):
    """
    Reproduce the production 80/20 split exactly (same seed / stratification),
    so every number here is comparable with the shipped 0.8460 baseline.
    """
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(labels))
    dev_idx, test_idx = train_test_split(
        idx, test_size=CONFIG["TEST_SIZE"],
        random_state=CONFIG["RANDOM_STATE"], stratify=labels,
    )
    return dev_idx, test_idx


# =============================================================================
# FEATURE BUILDER
# =============================================================================
def build_features(texts, sent, fit_idx, cfg, eval_idx=None):
    """
    Fit vectorizers on texts[fit_idx], transform texts[eval_idx].

    Indices are positions in the arrays passed in (absolute corpus positions in
    the feature search, dev-local positions in the error analysis). Passing
    `eval_idx` explicitly is what keeps a transform from silently covering rows
    it should not see - e.g. the reserved test split.
    """
    cfg = dict(cfg)
    cfg["word_ngram"] = tuple(cfg["word_ngram"])
    cfg["char_ngram"] = tuple(cfg["char_ngram"])

    word = TfidfVectorizer(
        max_features=cfg["word_max"],
        ngram_range=cfg["word_ngram"],
        min_df=cfg["word_min_df"],
        max_df=cfg["word_max_df"],
        sublinear_tf=True,
        strip_accents="unicode",
        token_pattern=r"\b[a-zA-Z][a-zA-Z_]+\b",
    )
    vecs = [word]
    if cfg["use_char"]:
        vecs.append(TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=cfg["char_ngram"],
            max_features=cfg["char_max"],
            min_df=cfg["char_min_df"],
            max_df=cfg["char_max_df"],
            sublinear_tf=True,
        ))

    tr = np.asarray(fit_idx)
    ev = (np.setdiff1d(np.arange(len(texts)), tr)
          if eval_idx is None else np.asarray(eval_idx))

    blocks = [v.fit_transform(texts[tr]) for v in vecs]
    X_fit = blocks[0] if len(blocks) == 1 else hstack(blocks)
    trans = [v.transform(texts[ev]) for v in vecs]
    X_eval = trans[0] if len(trans) == 1 else hstack(trans)

    se = SentimentExtractor()
    sent_src = sent if cfg.get("use_sentiment", True) else texts
    s_fit = se.extract_batch(list(sent_src[tr])).values
    s_eval = se.extract_batch(list(sent_src[ev])).values

    X_fit = hstack([X_fit, csr_matrix(s_fit)])
    X_eval = hstack([X_eval, csr_matrix(s_eval)])
    return X_fit, X_eval, ev, vecs


# =============================================================================
# METRICS
# =============================================================================
def score_all(y_true, y_pred, proba=None, classes=None, n_classes=6):
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro")),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro")),
        "per_class_f1": {},
        "per_class_precision": {},
        "per_class_recall": {},
    }
    f1s = f1_score(y_true, y_pred, average=None, labels=range(n_classes))
    ps = precision_score(y_true, y_pred, average=None, labels=range(n_classes))
    rs = recall_score(y_true, y_pred, average=None, labels=range(n_classes))
    for i, name in enumerate(ENCODER_CLASSES):
        out["per_class_f1"][name] = float(f1s[i])
        out["per_class_precision"][name] = float(ps[i])
        out["per_class_recall"][name] = float(rs[i])
    out["confusion_matrix"] = confusion_matrix(
        y_true, y_pred, labels=range(n_classes)).tolist()

    if proba is not None:
        # Column of the benign class in probability space. ENCODER_CLASSES is
        # the LabelEncoder's own order, so this is the right column.
        safe = ENCODER_CLASSES.index("not_cyberbullying")
        y_bin = (y_true != safe).astype(int)
        tox = 1.0 - proba[:, safe]
        try:
            out["tox_auc"] = float(roc_auc_score(y_bin, tox))
        except ValueError:
            pass
        # Recall at a 2% false-positive budget on the toxic-vs-benign task:
        # the operating point the moderation thresholds actually care about.
        order = np.argsort(-tox)
        cum_fp = np.cumsum((y_bin[order] == 0))
        cum_tp = np.cumsum((y_bin[order] == 1))
        budget = int(0.02 * (y_bin == 0).sum())
        allowed = np.where(cum_fp <= budget)[0]
        n_pos = max(int((y_bin == 1).sum()), 1)
        out["tox_recall@2pctFP"] = float(cum_tp[allowed].max() / n_pos)
        out["log_loss"] = float(log_loss(y_true, proba, labels=range(n_classes)))
    return out


def print_scores(tag, m):
    weak = {k: v for k, v in m["per_class_f1"].items() if v < 0.70}
    print(f"  {tag:34s} acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
          f"wF1={m['weighted_f1']:.4f} "
          f"not={m['per_class_f1']['not_cyberbullying']:.3f} "
          f"other={m['per_class_f1']['other_cyberbullying']:.3f}"
          + (f"  weak={ {k: round(v, 3) for k, v in weak.items()} }" if weak else ""))


def save_results(stage, payload):
    results = {}
    if os.path.exists(RESULTS_PATH):
        try:
            with open(RESULTS_PATH, encoding="utf-8") as f:
                results = json.load(f)
        except (json.JSONDecodeError, OSError):
            results = {}
    results[stage] = payload
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  -> {RESULTS_PATH}")


# =============================================================================
# STAGE 2: TF-IDF CONFIGURATION SEARCH
# =============================================================================
BASE_CFG = dict(
    text_key="neg",
    word_ngram=(1, 2),
    word_max=10000,
    word_min_df=2,
    word_max_df=0.95,
    use_char=False,
    char_ngram=(3, 5),
    char_max=50000,
    char_min_df=3,
    char_max_df=0.999,
    use_sentiment=True,
)

# Cheap, strong reference learner for the feature search: a linear SVM is
# seconds to fit while XGBoost on the same matrix takes minutes, and the
# ranking of feature sets is what we are after here.
def _probe(X_fit, y_fit, X_eval, y_eval, classes):
    clf = LinearSVC(C=1.0, class_weight=None, dual="auto", max_iter=3000)
    clf.fit(X_fit, y_fit)
    pred = clf.predict(X_eval)
    m = score_all(y_eval, pred, classes=classes)
    return m


def stage_features():
    """Rank TF-IDF configurations with a fixed linear probe on the dev split."""
    cache = load_cache()
    labels = cache["labels"]
    dev_idx, _ = get_split(labels)
    all_texts = {k: cache[k] for k in ("legacy", "clean", "neg")}
    all_sent = cache["sent"]
    classes = list(range(len(ENCODER_CLASSES)))

    # Inner split of dev: fit vs eval (used only for feature ranking)
    from sklearn.model_selection import train_test_split
    fit_idx, eval_idx = train_test_split(
        dev_idx, test_size=0.25, random_state=7, stratify=labels[dev_idx],
    )
    print(f"  feature-search fit={len(fit_idx)} eval={len(eval_idx)}")

    experiments = []

    def run_probe(cfg, name):
        """Fit on fit_idx, score on eval_idx only - never wider."""
        t0 = time.time()
        X_fit, X_eval, _, _ = build_features(
            all_texts[cfg["text_key"]], all_sent, fit_idx, cfg,
            eval_idx=eval_idx)
        m = _probe(X_fit, labels[fit_idx], X_eval, labels[eval_idx], classes)
        m["train_s"] = time.time() - t0
        m["n_features"] = int(X_fit.shape[1])
        m["cfg"] = cfg
        experiments.append((name, m))
        print_scores(f"{name} [{m['n_features']}f]", m)
        del X_fit, X_eval

    # --- 2a: preprocessing variants (isolates the preprocessing gain) -------
    pre_variants = [
        ("preprocessing: v1 (legacy text + v1 VADER)",
         dict(BASE_CFG, text_key="legacy", use_sentiment=False)),
        ("preprocessing: v1 text + raw VADER",
         dict(BASE_CFG, text_key="legacy")),
        ("preprocessing: v2 text + raw VADER",
         dict(BASE_CFG, text_key="clean")),
        ("preprocessing: v2 text + negation marks",
         dict(BASE_CFG, text_key="neg")),
    ]
    for name, cfg in pre_variants:
        run_probe(cfg, name)

    # --- 2b: word-level TF-IDF grid (on the winning preprocessing) --------
    word_grid = [
        dict(max=10000, ngram=(1, 2), min_df=2, max_df=0.95),
        dict(max=50000, ngram=(1, 2), min_df=2, max_df=0.95),
        dict(max=100000, ngram=(1, 2), min_df=2, max_df=0.95),
        dict(max=None, ngram=(1, 2), min_df=2, max_df=0.95),
        dict(max=None, ngram=(1, 2), min_df=2, max_df=0.999),
        dict(max=None, ngram=(1, 1), min_df=2, max_df=0.95),
        dict(max=None, ngram=(1, 3), min_df=2, max_df=0.95),
        dict(max=None, ngram=(1, 2), min_df=1, max_df=0.95),
        dict(max=None, ngram=(1, 2), min_df=3, max_df=0.95),
        dict(max=None, ngram=(1, 2), min_df=5, max_df=0.95),
        dict(max=None, ngram=(1, 2), min_df=2, max_df=0.6),
    ]
    for g in word_grid:
        cfg = dict(BASE_CFG, word_max=g["max"], word_ngram=g["ngram"],
                   word_min_df=g["min_df"], word_max_df=g["max_df"])
        run_probe(cfg, f"word n={g['ngram']} max={g['max']} "
                       f"min_df={g['min_df']} max_df={g['max_df']}")

    best_word = max(
        [e for e in experiments if e[0].startswith("word")],
        key=lambda e: e[1]["macro_f1"])[1]["cfg"]

    # --- 2c: add the character branch on top of the best word config ------
    char_grid = [
        dict(use_char=True, char_ngram=(3, 5), char_max=30000, char_min_df=3),
        dict(use_char=True, char_ngram=(3, 5), char_max=50000, char_min_df=3),
        dict(use_char=True, char_ngram=(2, 5), char_max=50000, char_min_df=3),
        dict(use_char=True, char_ngram=(3, 6), char_max=100000, char_min_df=3),
        dict(use_char=True, char_ngram=(4, 6), char_max=100000, char_min_df=3),
    ]
    for g in char_grid:
        cfg = dict(best_word, **g)
        run_probe(cfg, f"+char_wb {g['char_ngram']} max={g['char_max']} "
                       f"min_df={g['char_min_df']}")

    best_overall = max(experiments, key=lambda e: e[1]["macro_f1"])
    payload = {
        "generated": datetime.now().isoformat(),
        "probe": "LinearSVC(C=1.0)",
        "fit_rows": int(len(fit_idx)),
        "eval_rows": int(len(eval_idx)),
        "experiments": [{"name": n, **{k: v for k, v in m.items()
                                       if k != "confusion_matrix"}}
                        for n, m in experiments],
        "best_feature_cfg": best_overall[1]["cfg"],
        "best_feature_name": best_overall[0],
        "best_word_cfg": best_word,
    }
    save_results("features", payload)
    print(f"\n  BEST FEATURE SET: {best_overall[0]}  "
          f"macroF1={best_overall[1]['macro_f1']:.4f} "
          f"acc={best_overall[1]['accuracy']:.4f}")


# =============================================================================
# STAGE 3: CLASSIFIERS, XGBOOST CV, ENSEMBLE
# =============================================================================
def make_xgb(params, seed=CONFIG["RANDOM_STATE"]):
    from xgboost import XGBClassifier
    p = dict(
        n_estimators=600, max_depth=8, learning_rate=0.1, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=3, gamma=0.1, reg_alpha=0.1,
        reg_lambda=1.0, objective="multi:softprob", eval_metric="mlogloss",
        n_jobs=-1, random_state=seed, verbosity=0, tree_method="hist",
    )
    p.update(params)
    return XGBClassifier(**p)


def stage_models(feature_cfg=None, skip_xgb=False, xgb_folds=3):
    """
    Compare classifiers on the chosen feature set using 5-fold CV on the DEV
    split only. Also searches XGBoost hyperparameters and fits the ensemble
    weights on out-of-fold predictions (no test data touched).
    """
    cache = load_cache()
    labels = cache["labels"]
    dev_idx, _ = get_split(labels)
    all_texts = {k: cache[k] for k in ("legacy", "clean", "neg")}
    dev_sent = cache["sent"][dev_idx]

    if feature_cfg is None:
        prev = json.load(open(RESULTS_PATH, encoding="utf-8"))
        feature_cfg = prev["features"]["best_feature_cfg"]
    text_key = feature_cfg.get("text_key", "neg")
    print(f"Using feature config: {text_key} "
          f"word_max={feature_cfg['word_max']} "
          f"ngram={feature_cfg['word_ngram']} char={feature_cfg['use_char']}")

    classes = list(range(len(ENCODER_CLASSES)))
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                          random_state=CONFIG["RANDOM_STATE"])
    dev_labels = labels[dev_idx]

    # One shared feature matrix, CV folds index into it.
    X, _, _, _ = build_features(all_texts[text_key], cache["sent"], dev_idx,
                                dict(feature_cfg))
    print(f"  dev matrix: {X.shape}")

    candidates = {}
    results = {}

    def cv_eval(name, factory, folds=None):
        """
        K-fold CV on the dev split, collecting out-of-fold predictions.

        Out-of-fold predictions (not the fold-averaged accuracy) are kept so
        that ensemble weights can be fitted without touching the test set.
        """
        splitter = skf if folds is None or folds == N_FOLDS else StratifiedKFold(
            n_splits=folds, shuffle=True, random_state=CONFIG["RANDOM_STATE"])
        oof_pred = np.empty(len(dev_labels), dtype=int)
        oof_proba = np.zeros((len(dev_labels), len(ENCODER_CLASSES)))
        t0 = time.time()
        for tr, va in splitter.split(np.zeros(len(dev_labels)), dev_labels):
            model = factory()
            if type(model).__name__ == "XGBClassifier":
                # Early stopping on the fold's own validation part. This is
                # still dev-split data only - the test set is never involved.
                model.set_params(early_stopping_rounds=40)
                model.fit(X[tr], dev_labels[tr],
                          eval_set=[(X[va], dev_labels[va])], verbose=False)
            else:
                model.fit(X[tr], dev_labels[tr])
            oof_pred[va] = model.predict(X[va])
            if hasattr(model, "predict_proba"):
                oof_proba[va] = model.predict_proba(X[va])
            else:
                dec = model.decision_function(X[va])
                if dec.ndim == 1:
                    dec = np.column_stack([-dec, dec])
                e = np.exp(dec - dec.max(axis=1, keepdims=True))
                oof_proba[va] = e / e.sum(axis=1, keepdims=True)
        m = score_all(dev_labels, oof_pred, oof_proba)
        m["train_s"] = time.time() - t0
        results[name] = {"metrics": {k: v for k, v in m.items()
                                     if k != "confusion_matrix"},
                         "cm": m["confusion_matrix"], "folds": N_FOLDS}
        print_scores(f"[CV] {name} ({m['train_s']:.0f}s)", m)
        candidates[name] = (factory, oof_pred, oof_proba, m)
        # Save after every candidate so a long sweep is never lost.
        save_results("models", {"generated": datetime.now().isoformat(),
                                "feature_cfg": feature_cfg,
                                "n_dev": int(len(dev_labels)),
                                "folds": N_FOLDS, "results": results})
        return oof_pred, oof_proba

    # --- 3a: linear baselines -------------------------------------------
    # C is swept downward-biased on purpose: the CV trend shows the 122k-feature
    # space overfits above C ~ 0.5.
    cv_eval("LinearSVC C=0.25", lambda: LinearSVC(C=0.25, dual="auto", max_iter=3000))
    cv_eval("LinearSVC C=0.5", lambda: LinearSVC(C=0.5, dual="auto", max_iter=3000))
    cv_eval("LogReg C=1", lambda: LogisticRegression(
        C=1.0, max_iter=2000, solver="lbfgs", n_jobs=-1))
    cv_eval("LogReg C=4", lambda: LogisticRegression(
        C=4.0, max_iter=2000, solver="lbfgs", n_jobs=-1))
    # Imbalance handling check. The corpus is class-balanced, so class_weight
    # is expected to be a no-op; it is measured rather than assumed.
    cv_eval("LogReg C=1 balanced", lambda: LogisticRegression(
        C=1.0, max_iter=2000, solver="lbfgs", class_weight="balanced", n_jobs=-1))
    cv_eval("LinearSVC C=0.5 balanced", lambda: LinearSVC(
        C=0.5, class_weight="balanced", dual="auto", max_iter=3000))

    # --- 3b: XGBoost (CV, dev only) -------------------------------------
    # Budget reality, measured on this machine at the winning feature width
    # (36.8k x 121k sparse): LinearSVC 10s, LogisticRegression 77s,
    # ExtraTrees(100) 227s, and XGBoost >17 min for a single 300-tree depth-8
    # fit. Gradient boosting over 120k sparse columns is by far the slowest
    # candidate, so it gets fewer folds and an explicitly column-sampled grid.
    # Use --skip-xgb to skip it entirely (see the error/limitation notes).
    if not skip_xgb:
        xgb_grid = [
            # v1 settings, for a like-for-like comparison
            dict(n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.8,
                 colsample_bytree=0.8, min_child_weight=3, max_bin=256),
            # column-sampled: the affordable deep-tree variant
            dict(n_estimators=600, max_depth=6, learning_rate=0.1, subsample=0.8,
                 colsample_bytree=0.3, min_child_weight=5, reg_lambda=2.0,
                 max_bin=64),
        ]
        xgb_oof = []
        for g in xgb_grid:
            name = "XGB " + " ".join(f"{k}={v}" for k, v in g.items())
            oof_pred, oof_proba = cv_eval(name, lambda g=g: make_xgb(g),
                                          folds=xgb_folds)
            xgb_oof.append((name, g, oof_pred, oof_proba))
    else:
        xgb_oof = []

    # --- 3c: ensembles on out-of-fold predictions ------------------------
    best_xgb = (max(xgb_oof, key=lambda e: f1_score(dev_labels, e[2],
                                                   average="macro"))
                if xgb_oof else None)
    if best_xgb:
        print(f"\n  best XGB: {best_xgb[0]}")

    svc_name = max((k for k in results if k.startswith("LinearSVC C=")
                    and "balanced" not in k),
                   key=lambda k: results[k]["metrics"]["macro_f1"])
    lr_name = max((k for k in results if k.startswith("LogReg")
                   and "balanced" not in k),
                  key=lambda k: results[k]["metrics"]["macro_f1"])
    print(f"  best linear: {svc_name} | {lr_name}")

    ens_defs = {"SoftVote SVC+LR": [svc_name, lr_name]}
    if best_xgb:
        ens_defs["SoftVote SVC+XGB"] = [svc_name, best_xgb[0]]
        ens_defs["SoftVote SVC+LR+XGB"] = [svc_name, lr_name, best_xgb[0]]

    for label, member_names in ens_defs.items():
        parts = [candidates[n][2] for n in member_names]
        is_xgb_last = label.endswith("XGB")

        # Weight search over the OOF matrices: dev data only, no test leakage.
        best_w, best_mixed, best_f1 = None, None, -1.0
        for w_last in np.arange(0.0, 1.01, 0.1):
            w_rest = 1.0 - w_last
            if w_rest == 0:
                continue
            w_each = w_rest / (len(parts) - 1)
            mixed = sum(w_each * p for p in parts[:-1]) + w_last * parts[-1]
            f = f1_score(dev_labels, mixed.argmax(1), average="macro")
            if f > best_f1:
                best_f1, best_w, best_mixed = f, w_last, mixed
        m = score_all(dev_labels, best_mixed.argmax(1), best_mixed)
        weights = [round((1.0 - best_w) / (len(parts) - 1), 3)] * (len(parts) - 1)
        weights.append(round(best_w, 3))
        results[label] = {
            "metrics": {k: v for k, v in m.items() if k != "confusion_matrix"},
            "cm": m["confusion_matrix"],
            "members": member_names, "weights": weights,
        }
        print_scores(f"[CV] {label} w_last={best_w:.1f} {weights}", m)
        save_results("models", {"generated": datetime.now().isoformat(),
                                "feature_cfg": feature_cfg,
                                "n_dev": int(len(dev_labels)),
                                "folds": N_FOLDS, "results": results})

    best_name = max(results, key=lambda k: results[k]["metrics"]["macro_f1"])
    print(f"\n  BEST BY CV MACRO F1: {best_name} "
          f"macroF1={results[best_name]['metrics']['macro_f1']:.4f}")


# =============================================================================
# STAGE 4: MISCLASSIFICATION ANALYSIS
# =============================================================================
def stage_errors(feature_cfg=None):
    """Where does the current model fail, and what do the failures look like?"""
    cache = load_cache()
    labels = cache["labels"]
    dev_idx, test_idx = get_split(labels)
    all_texts = {k: cache[k] for k in ("legacy", "clean", "neg")}

    if feature_cfg is None:
        prev = json.load(open(RESULTS_PATH, encoding="utf-8"))
        feature_cfg = prev["features"]["best_feature_cfg"]
    text_key = feature_cfg.get("text_key", "neg")

    # Everything below stays inside the dev split: vectorizers are fitted on
    # dev-minus-holdout and the holdout is the only thing scored.
    from sklearn.model_selection import train_test_split as tts
    tr, _va = tts(dev_idx, test_size=0.2, random_state=11,
                  stratify=labels[dev_idx])
    tr_abs = np.sort(tr)
    va_abs = np.setdiff1d(dev_idx, tr_abs)
    X, Xva, _, _vecs = build_features(
        all_texts[text_key], cache["sent"], tr_abs, dict(feature_cfg),
        eval_idx=va_abs)
    y_tr = labels[tr_abs]
    y_va = labels[va_abs]

    clf = LinearSVC(C=0.5, dual="auto", max_iter=3000)
    clf.fit(X, y_tr)
    pred = clf.predict(Xva)

    m = score_all(y_va, pred)
    print_scores("LinearSVC C=0.5 (analysis holdout)", m)

    cm = np.array(m["confusion_matrix"])
    print("\n  CONFUSION MATRIX (rows=true, cols=pred)")
    print("    " + " ".join(f"{c[:6]:>7s}" for c in ENCODER_CLASSES))
    for i, c in enumerate(ENCODER_CLASSES):
        print(f"  {c:<22s}" + " ".join(f"{v:7d}" for v in cm[i]))

    # Off-diagonal mass per confusion pair
    print("\n  TOP CONFUSION PAIRS (count, true -> pred):")
    pairs = []
    for i in range(6):
        for j in range(6):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], ENCODER_CLASSES[i], ENCODER_CLASSES[j]))
    pairs.sort(reverse=True)
    for cnt, t, p in pairs[:12]:
        print(f"    {cnt:5d}  {t} -> {p}")

    # Length effect
    lens = np.array([len(str(t)) for t in all_texts[text_key][va_abs]])
    correct = pred == y_va
    print("\n  ACCURACY BY CLEANED TEXT LENGTH:")
    for lo, hi in [(0, 60), (60, 100), (100, 150), (150, 10 ** 9)]:
        msk = (lens >= lo) & (lens < hi)
        if msk.sum():
            print(f"    {lo:3d}-{hi if hi < 10**8 else '+':>4} chars: n={msk.sum():5d} "
                  f"acc={correct[msk].mean():.4f}")

# Negation subset: does the model handle negated insults?
    raw_dev = all_texts["neg"][va_abs]
    has_neg = np.array([any(w in str(t).split() for w in ("not", "no", "never"))
                        for t in raw_dev])
    if has_neg.sum():
        print(f"\n  TWEETS CONTAINING A NEGATION: n={has_neg.sum()} "
              f"acc={correct[has_neg].mean():.4f} | "
              f"without: n={(~has_neg).sum()} acc={correct[~has_neg].mean():.4f}")

    # Sample errors for the two weak classes
    print("\n  SAMPLE MISCLASSIFICATIONS (true -> pred, text):")
    shown = 0
    for i in np.where(~correct)[0]:
        t_cls = ENCODER_CLASSES[y_va[i]]
        if t_cls not in ("not_cyberbullying", "other_cyberbullying"):
            continue
        print(f"    [{t_cls} -> {ENCODER_CLASSES[pred[i]]}] "
              f"{str(all_texts['neg'][va_abs[i]])[:150]}")
        shown += 1
        if shown >= 15:
            break

    # Token-level error profile restricted to the two weak classes: which
    # tokens appear most often in their mistakes relative to their correct
    # predictions. This is a within-class contrast, so it isolates the
    # vocabulary that drives the not/other confusion.
    print("\n  TOKENS MOST OVER-REPRESENTED IN WEAK-CLASS ERRORS "
          "(err / (err + correct) within not_cyberbullying + other_cyberbullying):")
    from collections import Counter
    weak = np.array([ENCODER_CLASSES[y] in ("not_cyberbullying",
                                            "other_cyberbullying")
                     for y in y_va])
    err_tokens, ok_tokens = Counter(), Counter()
    for i in np.where(weak)[0]:
        toks = str(all_texts["neg"][va_abs[i]]).split()
        (err_tokens if not correct[i] else ok_tokens).update(toks)
    common = {w for w, c in ok_tokens.items() if c >= 50}
    ranked = sorted(((c / (c + ok_tokens[w]), c, ok_tokens[w], w)
                     for w, c in err_tokens.items() if w in common),
                    reverse=True)[:20]
    for ratio, err_n, ok_n, w in ranked:
        print(f"    {w:<18s} error_rate={ratio:.2f}  errors={err_n:4d}  "
              f"correct={ok_n:4d}")

    # Controlled preprocessing ablation on the negation subset: identical
    # holdout and identical probe, only the cleaning pipeline differs.
    print("\n  NEGATION ABLATION (same holdout, LinearSVC C=0.5, v1 vs v2 text):")
    neg_mask = np.array([any(w in str(t).split() for w in ("not", "no", "never",
                                                            "cannot", "dont"))
                         for t in all_texts["legacy"][va_abs]])
    ablation = {}
    for key, label in (("legacy", "v1 preprocessing"), ("neg", "v2 preprocessing")):
        cfg = (dict(feature_cfg) if key != "legacy"
               else dict(BASE_CFG, text_key="legacy", use_sentiment=False,
                         word_max=10000, word_min_df=2, use_char=False))
        Xa, Xb, _, _ = build_features(all_texts[key], cache["sent"], tr_abs,
                                      cfg, eval_idx=va_abs)
        pa = LinearSVC(C=0.5, dual="auto", max_iter=3000).fit(
            Xa, y_tr).predict(Xb)
        ok = pa == y_va
        ablation[label] = {
            "accuracy": float(ok.mean()),
            "negation_subset_accuracy": float(ok[neg_mask].mean()),
            "n_negation": int(neg_mask.sum()),
        }
        print(f"    {label:22s} overall={ok.mean():.4f}  "
              f"negation_subset={ok[neg_mask].mean():.4f} "
              f"(n={int(neg_mask.sum())})")

    save_results("errors", {"metrics": {k: v for k, v in m.items()
                                        if k != "confusion_matrix"},
                            "cm": m["confusion_matrix"],
                            "negation_ablation": ablation,
                            "accuracy_by_length": {
                                f"{lo}-{hi if hi < 10**8 else '+'}":
                                    {"n": int(msk.sum()),
                                     "accuracy": float(correct[msk].mean())}
                                for lo, hi in [(0, 60), (60, 100), (100, 150),
                                               (150, 10 ** 9)]
                                if (msk := ((lens >= lo) & (lens < hi))).sum()},
                            "top_pairs": [{"count": c, "true": t, "pred": p}
                                          for c, t, p in pairs[:12]]})


# =============================================================================
# STAGE 5: FINAL
# =============================================================================
def _transform_with(vecs, texts, sent_texts):
    """Apply already-fitted vectorizers + VADER to new rows."""
    blocks = [v.transform(texts) for v in vecs]
    X = blocks[0] if len(blocks) == 1 else hstack(blocks)
    s = SentimentExtractor().extract_batch(list(sent_texts)).values
    return hstack([X, csr_matrix(s)])


def _legacy_cfg():
    """The v1 feature configuration, reproduced from cached legacy text."""
    return dict(BASE_CFG, text_key="legacy", use_sentiment=False,
                word_max=10000, word_ngram=(1, 2), word_min_df=2,
                word_max_df=0.95, use_char=False)


def stage_final(force_baseline=False):
    """
    Fit the selected configuration on the full dev split (80% of the corpus),
    then score it ONCE on the reserved 20% test split.

    The v1 baseline (legacy text + legacy TF-IDF + legacy XGBoost settings) is
    retrained on the same dev split and scored on the same test split, so the
    before/after comparison is like-for-like.
    """
    cache = load_cache()
    labels = cache["labels"]
    dev_idx, test_idx = get_split(labels)
    all_texts = {k: cache[k] for k in ("legacy", "clean", "neg")}

    with open(RESULTS_PATH, encoding="utf-8") as f:
        prev = json.load(f)
    feature_cfg = prev["features"]["best_feature_cfg"]
    text_key = feature_cfg.get("text_key", "neg")
    classes = list(range(len(ENCODER_CLASSES)))

    print("\n  Fitting on the full 80% dev split. The 20% test split is scored "
          "exactly once, below.")

    # --- new model -------------------------------------------------------
    X, _, _, vecs = build_features(all_texts[text_key], cache["sent"], dev_idx,
                                   dict(feature_cfg), eval_idx=test_idx)
    Xtest = _transform_with(vecs, all_texts[text_key][test_idx],
                            cache["sent"][test_idx])
    y_dev, y_test = labels[dev_idx], labels[test_idx]
    print(f"  dev matrix {X.shape}, test matrix {Xtest.shape}")

    model, model_name = _build_final_model(feature_cfg, prev)
    t0 = time.time()
    model.fit(X, y_dev)
    fit_s = time.time() - t0
    pred = model.predict(Xtest)
    proba = model.predict_proba(Xtest)

    m = score_all(y_test, pred, proba, classes)
    print_scores(f"FINAL {model_name} (held-out test, fit {fit_s:.0f}s)", m)
    print(f"  tox_auc={m.get('tox_auc'):.4f} "
          f"recall@2%FP={m.get('tox_recall@2pctFP'):.4f} "
          f"log_loss={m.get('log_loss'):.4f}")

    print("\n" + classification_report(y_test, pred, target_names=ENCODER_CLASSES))
    print("CONFUSION MATRIX (rows=true, cols=pred)")
    print("    " + " ".join(f"{c[:7]:>8s}" for c in ENCODER_CLASSES))
    for i, c in enumerate(ENCODER_CLASSES):
        print(f"  {c:<22s}" + " ".join(f"{v:8d}" for v in m["confusion_matrix"][i]))

# --- v1 baseline on the same split ------------------------------------
    # The baseline XGBoost fit costs ~10 min, so it can be reused from the
    # saved results when only the candidate selection changed.
    prev_final = prev.get("final", {})
    cached_base = prev_final.get("baseline_test_metrics") if not force_baseline else None
    if cached_base:
        mb = cached_base
        print_scores("BASELINE v1 (reused from previous final run)", mb)
    else:
        lcfg = _legacy_cfg()
        Xb, _, _, lvecs = build_features(all_texts["legacy"], None, dev_idx,
                                         lcfg, eval_idx=test_idx)
        Xb_test = _transform_with(lvecs, all_texts["legacy"][test_idx],
                                  all_texts["legacy"][test_idx])
        from xgboost import XGBClassifier
        from sklearn.utils.class_weight import compute_sample_weight
        base = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=3, gamma=0.1, reg_alpha=0.1,
                             reg_lambda=1.0, objective="multi:softprob",
                             eval_metric="mlogloss", n_jobs=-1, random_state=42,
                             verbosity=0, tree_method="hist")
        base.fit(Xb, y_dev,
                 sample_weight=compute_sample_weight("balanced", y_dev))
        bpred = base.predict(Xb_test)
        bprob = base.predict_proba(Xb_test)
        mb = score_all(y_test, bpred, bprob)
        print_scores("BASELINE v1 features + v1 XGBoost (held-out test)", mb)
    print(f"  tox_auc={mb.get('tox_auc', float('nan')):.4f} "
          f"recall@2%FP={mb.get('tox_recall@2pctFP', float('nan')):.4f} "
          f"log_loss={mb.get('log_loss', float('nan')):.4f}")
    print(f"\n  DELTA accuracy {m['accuracy'] - mb['accuracy']:+.4f}  "
          f"macroF1 {m['macro_f1'] - mb['macro_f1']:+.4f}  "
          f"weightedF1 {m['weighted_f1'] - mb['weighted_f1']:+.4f}")
    for cls in ENCODER_CLASSES:
        d = m["per_class_f1"][cls] - mb["per_class_f1"][cls]
        print(f"    {cls:22s} F1 {mb['per_class_f1'][cls]:.4f} -> "
              f"{m['per_class_f1'][cls]:.4f}  ({d:+.4f})")

    save_results("final", {
        "generated": datetime.now().isoformat(),
        "model": model_name,
        "feature_cfg": feature_cfg,
        "fit_seconds": fit_s,
        "test_metrics": {k: v for k, v in m.items() if k != "confusion_matrix"},
        "test_cm": m["confusion_matrix"],
        "baseline_test_metrics": {k: v for k, v in mb.items()
                                  if k != "confusion_matrix"},
    })
    print("\n  To regenerate the production artifacts with this "
          "configuration:\n      python train_cyberbullying_model.py")


def _member_from_name(name):
    """Rebuild a CV-evaluated candidate from its recorded name."""
    if name.startswith("LinearSVC"):
        return LinearSVC(C=float(re.search(r"C=([\d.]+)", name).group(1)),
                         class_weight="balanced" if "balanced" in name else None,
                         dual="auto", max_iter=3000)
    if name.startswith("LogReg"):
        return LogisticRegression(
            C=float(re.search(r"C=([\d.]+)", name).group(1)),
            max_iter=2000, solver="lbfgs",
            class_weight="balanced" if "balanced" in name else None, n_jobs=-1)
    if name.startswith("XGB"):
        return make_xgb(_parse_xgb_params(name))
    raise ValueError(f"unknown candidate: {name}")


def _parse_xgb_params(name):
    params = dict(n_estimators=600, max_depth=8, learning_rate=0.1,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=3)
    for token in name.split()[1:]:
        if "=" in token:
            key, val = token.split("=")
            params[key] = int(val) if val.isdigit() else float(val)
    return params


def _build_final_model(feature_cfg, prev):
    """
    Rebuild the CV-winning configuration as a single estimator.

    Selection uses the same shared rule as run_training_pipeline():
    select_best_candidate - weighted F1, then macro F1 inside the noise band,
    then probability quality. All evidence is dev-only cross-validation.
    """
    from train_cyberbullying_model import select_best_candidate

    res = prev["models"]["results"]
    scores = {k: {"weighted_f1": v["metrics"]["weighted_f1"],
                  "macro_f1": v["metrics"]["macro_f1"],
                  "log_loss": v["metrics"].get("log_loss", float("inf"))}
              for k, v in res.items()}
    name = select_best_candidate(scores)
    print(f"  selected configuration: {name} "
          f"(CV weightedF1={scores[name]['weighted_f1']:.4f}, "
          f"macroF1={scores[name]['macro_f1']:.4f}, "
          f"log_loss={scores[name]['log_loss']:.4f})")
    if name.startswith("SoftVote"):
        from train_cyberbullying_model import SoftVotingEnsemble
        members = [_member_from_name(m) for m in res[name]["members"]]
        weights = res[name].get("weights")
        return (SoftVotingEnsemble(members, weights=weights), name)
    return _member_from_name(name), name


# =============================================================================
# CLI
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Optimization harness for the cyberbullying model")
    parser.add_argument("stage", choices=[
        "cache", "features", "models", "errors", "final", "all"])
    parser.add_argument("--force", action="store_true",
                        help="Rebuild the preprocessing cache")
    parser.add_argument("--skip-xgb", action="store_true",
                        help="Skip the (very slow) XGBoost CV sweep")
    parser.add_argument("--xgb-folds", type=int, default=3,
                        help="Folds used for the XGBoost sweep (default 3)")
    args = parser.parse_args()

    stages = (["cache", "features", "models", "errors", "final"]
              if args.stage == "all" else [args.stage])
    for s in stages:
        print("=" * 72)
        print(f"  STAGE: {s.upper()}")
        print("=" * 72)
        t0 = time.time()
        {"cache": lambda: stage_cache(force=args.force),
         "features": stage_features,
         "models": lambda: stage_models(skip_xgb=args.skip_xgb,
                                        xgb_folds=args.xgb_folds),
         "errors": stage_errors,
         "final": stage_final}[s]()
        print(f"  stage {s} finished in {time.time() - t0:.1f}s\n")


if __name__ == "__main__":
    main()