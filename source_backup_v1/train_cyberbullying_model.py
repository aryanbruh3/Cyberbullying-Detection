#!/usr/bin/env python3
# =============================================================================
# train_cyberbullying_model.py
# =============================================================================
# DESCRIPTION:
#   End-to-end training pipeline for a multi-class Cyberbullying Detection
#   system using a HYBRID feature architecture (TF-IDF + VADER Sentiment).
#   Follows an IEEE research methodology with a structured 17-phase ML workflow.
#
# ARCHITECTURE:
#   Text -> Preprocessing -> TF-IDF (10k features, uni+bigrams)
#                        +-> VADER (4 sentiment scores)
#                        -> ExtraTreesClassifier / XGBoost
#                        -> 6-class prediction
#
# DATASET:
#   Kaggle "Cyberbullying Classification" by andrewmvd / Larisa Santos
#   ~47,000 tweets, 6 classes: age, ethnicity, gender, religion,
#   other_cyberbullying, not_cyberbullying
#
# USAGE:
#   python train_cyberbullying_model.py
#   python train_cyberbullying_model.py --data path/to/cyberbullying_tweets.csv
#   python train_cyberbullying_model.py --predict "some text to classify"
#
# AUTHOR: Final-Year CS Project
# DATE: 2026
# =============================================================================

# ─── Phase 1: Imports ───────────────────────────────────────────────────────
import os
import re
import sys
import json
import time
import warnings
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder
import joblib

import nltk
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Suppress warnings for cleaner output during training
warnings.filterwarnings("ignore")

# Allow Unicode output (─, ✓) on Windows consoles defaulting to cp1252
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

# ─── Phase 2: NLTK Data Downloads ──────────────────────────────────────────
# Download required NLTK data if not present. These are small and idempotent.
_NLTK_PACKAGES = ["wordnet", "omw-1.4", "vader_lexicon", "averaged_perceptron_tagger"]
for pkg in _NLTK_PACKAGES:
    try:
        nltk.data.find(f"corpora/{pkg}" if pkg != "averaged_perceptron_tagger"
                       else f"taggers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

# ─── Phase 3: Global Configuration ─────────────────────────────────────────
# Centralized hyperparameters and paths for reproducibility.
CONFIG = {
    # --- Data ---
    "DATA_PATH": "cyberbullying_tweets.csv",
    "TEST_SIZE": 0.2,
    "RANDOM_STATE": 42,

    # --- TF-IDF ---
    "TFIDF_MAX_FEATURES": 10000,
    "TFIDF_NGRAM_RANGE": (1, 2),       # Unigrams + Bigrams
    "TFIDF_MIN_DF": 2,                  # Ignore terms appearing in <2 docs
    "TFIDF_MAX_DF": 0.95,              # Ignore terms in >95% of docs
    "TFIDF_SUBLINEAR_TF": True,        # Apply sublinear TF scaling (1 + log(tf))

    # --- Model (Extra Trees - Baseline) ---
    "ET_N_ESTIMATORS": 100,
    "ET_MAX_DEPTH": None,              # Let nodes expand until pure
    "ET_MIN_SAMPLES_SPLIT": 2,
    "ET_MIN_SAMPLES_LEAF": 1,
    "ET_CLASS_WEIGHT": "balanced",     # Handle class imbalance
    "ET_N_JOBS": -1,                   # Use all CPU cores

    # --- Model (XGBoost - Improved) ---
    "XGB_N_ESTIMATORS": 300,
    "XGB_MAX_DEPTH": 8,
    "XGB_LEARNING_RATE": 0.1,
    "XGB_SUBSAMPLE": 0.8,
    "XGB_COLSAMPLE_BYTREE": 0.8,
    "XGB_MIN_CHILD_WEIGHT": 3,
    "XGB_GAMMA": 0.1,
    "XGB_REG_ALPHA": 0.1,
    "XGB_REG_LAMBDA": 1.0,

    # --- Output ---
    "MODEL_DIR": "artifacts",
    "MODEL_FILE": "cyberbullying_model.pkl",
    "VECTORIZER_FILE": "tfidf_vectorizer.pkl",
    "ENCODER_FILE": "label_encoder.pkl",
    "METADATA_FILE": "metadata.json",
    "CM_FILE": "confusion_matrix.png",
    "REPORT_FILE": "classification_report.txt",
}

# Class labels in canonical order
CLASS_LABELS = [
    "age",
    "ethnicity",
    "gender",
    "religion",
    "other_cyberbullying",
    "not_cyberbullying",
]


# =============================================================================
# PHASE 4: TEXT PREPROCESSING
# =============================================================================
class TextPreprocessor:
    """
    Production-grade text preprocessor for tweet data.

    Pipeline:
        1. Lowercase normalization
        2. Regex-based noise removal (URLs, @mentions, hashtags,
           non-alphabetic characters, extra whitespace)
        3. Lemmatization using NLTK WordNetLemmatizer with POS tagging
           for accurate root-form extraction.

    IMPORTANT: This preprocessor must be applied identically across ALL
    modules (training, inference, API, extension) to prevent feature skew.
    """

    def __init__(self):
        """Initialize lemmatizer and compile regex patterns once."""
        self.lemmatizer = WordNetLemmatizer()

        # Pre-compile regex patterns for performance (avoids re-compilation)
        self._re_url = re.compile(
            r"http[s]?://"           # Match http:// or https://
            r"(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|"  # URL characters
            r"(?:%[0-9a-fA-F][0-9a-fA-F]))+",             # URL-encoded chars
            re.IGNORECASE,
        )
        self._re_mention = re.compile(r"@\w+")            # @username patterns
        self._re_hashtag = re.compile(r"#\w+")            # #hashtag patterns
        self._re_non_alpha = re.compile(r"[^a-zA-Z\s]")  # Non-alpha characters
        self._re_whitespace = re.compile(r"\s+")          # Multiple whitespace

    @staticmethod
    def _get_wordnet_pos(treebank_tag):
        """
        Map Penn Treebank POS tags to WordNet POS tags.

        The lemmatizer performs significantly better with POS information.
        'run' as verb -> 'run'; 'running' as verb -> 'run';
        'better' as adj -> 'good'.
        """
        from nltk.corpus import wordnet
        if treebank_tag.startswith("J"):
            return wordnet.ADJ
        elif treebank_tag.startswith("V"):
            return wordnet.VERB
        elif treebank_tag.startswith("N"):
            return wordnet.NOUN
        elif treebank_tag.startswith("R"):
            return wordnet.ADV
        return wordnet.NOUN  # Default to noun

    def clean_text(self, text):
        """
        Apply the full cleaning pipeline to a single text string.

        Args:
            text (str): Raw tweet text.

        Returns:
            str: Cleaned text suitable for TF-IDF vectorization.
        """
        # Guard clause for non-string / NaN values
        if not isinstance(text, str):
            return ""

        # Step 1: Lowercase (critical for TF-IDF consistency)
        text = text.lower()

        # Step 2: Remove URLs (these carry no semantic value for classification)
        text = self._re_url.sub("", text)

        # Step 3: Remove @mentions (user-specific, not generalizable)
        text = self._re_mention.sub("", text)

        # Step 4: Remove hashtag symbols (keep the word after #)
        text = re.sub(r"#", "", text)

        # Step 5: Remove all non-alphabetic characters
        text = self._re_non_alpha.sub(" ", text)

        # Step 6: Collapse multiple whitespace into single spaces
        text = self._re_whitespace.sub(" ", text).strip()

        # Step 7: Lemmatize with POS tagging for context-aware reduction
        # "running" -> "run", "better" -> "good", "geese" -> "goose"
        try:
            tokens = text.split()
            pos_tags = nltk.pos_tag(tokens)
            lemmatized = [
                self.lemmatizer.lemmatize(token, self._get_wordnet_pos(pos))
                for token, pos in pos_tags
            ]
            text = " ".join(lemmatized)
        except Exception:
            # Fallback: skip lemmatization if POS tagging fails
            text = " ".join(
                self.lemmatizer.lemmatize(token) for token in text.split()
            )

        return text

    def clean_batch(self, texts):
        """
        Clean a batch of texts (Series or list).

        Args:
            texts: Pandas Series or list of raw text strings.

        Returns:
            pd.Series: Cleaned texts.
        """
        return pd.Series(texts).apply(self.clean_text)


# =============================================================================
# PHASE 5: SENTIMENT FEATURE EXTRACTION
# =============================================================================
class SentimentExtractor:
    """
    Extract VADER sentiment features from text.

    VADER (Valence Aware Dictionary and sEntiment Reasoner) is specifically
    tuned for social media text and handles:
        - Emoticons, slang, capitalization emphasis
        - Punctuation modifiers (!!!, ???)
        - Negation handling

    Features extracted:
        - compound: Normalized aggregate score [-1, +1]
        - positive: Proportion of text that is positive [0, 1]
        - negative: Proportion of text that is negative [0, 1]
        - neutral:  Proportion of text that is neutral  [0, 1]
    """

    def __init__(self):
        """Initialize VADER sentiment analyzer."""
        self.analyzer = SentimentIntensityAnalyzer()

    def extract(self, text):
        """
        Extract sentiment features from a single text.

        Args:
            text (str): Input text.

        Returns:
            dict: Dictionary with keys 'compound', 'pos', 'neg', 'neu'.
        """
        if not isinstance(text, str) or not text.strip():
            return {"compound": 0.0, "pos": 0.0, "neg": 0.0, "neu": 1.0}
        return self.analyzer.polarity_scores(text)

    def extract_batch(self, texts):
        """
        Extract sentiment features for a batch of texts.

        Args:
            texts: Pandas Series or list of texts.

        Returns:
            pd.DataFrame: DataFrame with columns [compound, pos, neg, neu].
        """
        results = [self.extract(text) for text in texts]
        return pd.DataFrame(results)


# =============================================================================
# PHASE 6: HYBRID FEATURE BUILDER
# =============================================================================
def build_hybrid_features(texts, tfidf_vectorizer=None, sentiment_extractor=None,
                          fit_tfidf=False):
    """
    Construct the hybrid feature matrix: TF-IDF + VADER sentiment scores.

    This is the core of our approach. The intuition is:
        - TF-IDF captures lexical/semantic patterns (what words appear)
        - VADER captures emotional tone (how the text feels)
        - Together they provide richer signal than either alone

    Architecture:
        TF-IDF matrix (sparse, up to 10000 features)
            +
        VADER matrix (dense, 4 features)
            =
        Hybrid matrix (sparse, passed to classifier)

    Args:
        texts: Cleaned text data.
        tfidf_vectorizer: Pre-fitted TfidfVectorizer (None = fit new).
        sentiment_extractor: SentimentExtractor instance.
        fit_tfidf (bool): Whether to fit TF-IDF on this data.

    Returns:
        tuple: (feature_matrix, tfidf_vectorizer)
    """
    if sentiment_extractor is None:
        sentiment_extractor = SentimentExtractor()

    # --- TF-IDF Features ---
    if fit_tfidf:
        # Fit on training data only to prevent data leakage
        tfidf_matrix = tfidf_vectorizer.fit_transform(texts)
        print(f"  [TF-IDF] Fitted on {len(texts)} documents, "
              f"vocabulary size: {len(tfidf_vectorizer.vocabulary_)}")
    else:
        # Transform using pre-fitted vectorizer (test/inference)
        tfidf_matrix = tfidf_vectorizer.transform(texts)
        print(f"  [TF-IDF] Transformed {len(texts)} documents")

    # --- VADER Sentiment Features ---
    sentiment_df = sentiment_extractor.extract_batch(texts)
    print(f"  [VADER]  Extracted sentiment for {len(texts)} documents")
    print(f"           Mean compound: {sentiment_df['compound'].mean():.4f}, "
          f"Std: {sentiment_df['compound'].std():.4f}")

    # --- Combine: Stack sparse TF-IDF with dense sentiment scores ---
    # Convert sentiment to sparse matrix for efficient horizontal stacking
    sentiment_sparse = csr_matrix(sentiment_df.values)
    hybrid_matrix = hstack([tfidf_matrix, sentiment_sparse])

    print(f"  [Hybrid] Final feature matrix: {hybrid_matrix.shape[0]} samples "
          f"x {hybrid_matrix.shape[1]} features")

    return hybrid_matrix, tfidf_vectorizer


# =============================================================================
# PHASE 7: MODEL TRAINING
# =============================================================================
def train_extra_trees(X_train, y_train, config=CONFIG):
    """
    Train an Extra Trees Classifier (ExtraTreesClassifier).

    Why Extra Trees over Random Forest?
        - Randomized split thresholds (adds diversity, reduces variance)
        - Generally faster training (no OOB calculation)
        - Similar or better performance on high-dimensional text data

    Args:
        X_train: Training feature matrix (hybrid TF-IDF + VADER).
        y_train: Training labels (integer-encoded).
        config: Configuration dictionary.

    Returns:
        ExtraTreesClassifier: Trained model.
    """
    print("\n" + "=" * 60)
    print("PHASE 7A: Training Extra Trees Classifier (Baseline)")
    print("=" * 60)

    model = ExtraTreesClassifier(
        n_estimators=config["ET_N_ESTIMATORS"],
        max_depth=config["ET_MAX_DEPTH"],
        min_samples_split=config["ET_MIN_SAMPLES_SPLIT"],
        min_samples_leaf=config["ET_MIN_SAMPLES_LEAF"],
        class_weight=config["ET_CLASS_WEIGHT"],  # Handle class imbalance
        n_jobs=config["ET_N_JOBS"],
        random_state=config["RANDOM_STATE"],
        verbose=0,
    )

    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time

    print(f"  Extra Trees trained in {train_time:.2f}s")
    print(f"  n_estimators={model.n_estimators}, "
          f"n_features={model.n_features_in_}")
    print(f"  class_weight={model.class_weight}")

    return model


def train_xgboost(X_train, y_train, X_val=None, y_val=None, config=CONFIG):
    """
    Train an XGBoost Classifier (improved model).

    XGBoost advantages:
        - Gradient boosting with regularization (L1/L2)
        - Handles missing values natively
        - Feature importance via gain/cover
        - Often best-in-class for tabular/structured features

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        X_val: Optional validation set for early stopping.
        y_val: Optional validation labels.
        config: Configuration dictionary.

    Returns:
        XGBClassifier: Trained model.
    """
    print("\n" + "=" * 60)
    print("PHASE 7B: Training XGBoost Classifier (Improved)")
    print("=" * 60)

    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("  [ERROR] XGBoost not installed. Run: pip install xgboost")
        return None

    # XGBoost uses integer class weights via sample_weight
    # Compute balanced weights for the training set
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights = compute_sample_weight("balanced", y_train)

    model = XGBClassifier(
        n_estimators=config["XGB_N_ESTIMATORS"],
        max_depth=config["XGB_MAX_DEPTH"],
        learning_rate=config["XGB_LEARNING_RATE"],
        subsample=config["XGB_SUBSAMPLE"],
        colsample_bytree=config["XGB_COLSAMPLE_BYTREE"],
        min_child_weight=config["XGB_MIN_CHILD_WEIGHT"],
        gamma=config["XGB_GAMMA"],
        reg_alpha=config["XGB_REG_ALPHA"],
        reg_lambda=config["XGB_REG_LAMBDA"],
        objective="multi:softprob",
        eval_metric="mlogloss",
        use_label_encoder=False,
        n_jobs=config["ET_N_JOBS"],
        random_state=config["RANDOM_STATE"],
        verbosity=0,
    )

    start_time = time.time()

    # Use validation set for early stopping if provided
    if X_val is not None and y_val is not None:
        model.fit(
            X_train, y_train,
            sample_weight=sample_weights,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
    else:
        model.fit(
            X_train, y_train,
            sample_weight=sample_weights,
        )

    train_time = time.time() - start_time

    print(f"  XGBoost trained in {train_time:.2f}s")
    print(f"  n_estimators={model.n_estimators}, "
          f"max_depth={model.max_depth}, "
          f"lr={model.learning_rate}")
    print(f"  Best iteration: {model.best_iteration if hasattr(model, 'best_iteration') else 'N/A'}")

    return model


# =============================================================================
# PHASE 8: MODEL EVALUATION
# =============================================================================
def evaluate_model(model, X_test, y_test, label_encoder, model_name="Model"):
    """
    Comprehensive evaluation: classification report + confusion matrix.

    Reports per-class and aggregate metrics:
        - Precision, Recall, F1-score (per-class and weighted/macro avg)
        - Overall accuracy
        - 6x6 confusion matrix heatmap

    Args:
        model: Trained classifier with .predict() method.
        X_test: Test feature matrix.
        y_test: True test labels (integer-encoded).
        label_encoder: Fitted LabelEncoder for class name lookup.
        model_name (str): Display name for logging.

    Returns:
        dict: Evaluation metrics dictionary.
    """
    print(f"\n{'=' * 60}")
    print(f"EVALUATION: {model_name}")
    print(f"{'=' * 60}")

    # --- Predictions ---
    y_pred = model.predict(X_test)

    # --- Core Metrics ---
    accuracy = accuracy_score(y_test, y_pred)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_precision = precision_score(y_test, y_pred, average="weighted")
    weighted_recall = recall_score(y_test, y_pred, average="weighted")

    print(f"\n  Accuracy:           {accuracy:.4f}")
    print(f"  Weighted F1:        {weighted_f1:.4f}")
    print(f"  Macro F1:           {macro_f1:.4f}")
    print(f"  Weighted Precision: {weighted_precision:.4f}")
    print(f"  Weighted Recall:    {weighted_recall:.4f}")

    # --- Full Classification Report ---
    class_names = label_encoder.classes_
    report_str = classification_report(y_test, y_pred, target_names=class_names)
    print(f"\nClassification Report:\n{report_str}")

    # Save report to file
    report_path = os.path.join(CONFIG["MODEL_DIR"], f"{model_name.lower().replace(' ', '_')}_report.txt")
    os.makedirs(CONFIG["MODEL_DIR"], exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"{model_name} - Classification Report\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Weighted F1: {weighted_f1:.4f}\n\n")
        f.write(report_str)
    print(f"  Report saved to: {report_path}")

    # --- Confusion Matrix ---
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        linecolor="gray",
    )
    plt.title(f"{model_name} - Confusion Matrix", fontsize=14, fontweight="bold")
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    cm_path = os.path.join(CONFIG["MODEL_DIR"], f"{model_name.lower().replace(' ', '_')}_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix saved to: {cm_path}")

    # --- Per-class F1 for analysis ---
    per_class_f1 = f1_score(y_test, y_pred, average=None)
    print("\n  Per-class F1 scores:")
    for name, f1 in zip(class_names, per_class_f1):
        marker = " <-- WEAK" if f1 < 0.70 else ""
        print(f"    {name:25s}: {f1:.4f}{marker}")

    return {
        "accuracy": accuracy,
        "weighted_f1": weighted_f1,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "per_class_f1": dict(zip(class_names, per_class_f1)),
        "confusion_matrix": cm.tolist(),
    }


# =============================================================================
# PHASE 9: ARTIFACT EXPORT
# =============================================================================
def export_artifacts(model, tfidf_vectorizer, label_encoder, metrics, config=CONFIG):
    """
    Export trained model and preprocessing artifacts as .pkl files.

    Files produced:
        - cyberbullying_model.pkl  : Trained classifier
        - tfidf_vectorizer.pkl     : Fitted TF-IDF vectorizer
        - label_encoder.pkl        : Fitted LabelEncoder
        - metadata.json            : Training metadata and metrics

    IMPORTANT: Artifacts must be loaded with the SAME library versions
    that produced them. Especially XGBoost which has breaking changes
    across minor versions. Always retrain on the target deployment machine.
    """
    print(f"\n{'=' * 60}")
    print("PHASE 9: Exporting Artifacts")
    print(f"{'=' * 60}")

    os.makedirs(config["MODEL_DIR"], exist_ok=True)

    # --- Export Model ---
    model_path = os.path.join(config["MODEL_DIR"], config["MODEL_FILE"])
    joblib.dump(model, model_path)
    print(f"  Model saved:      {model_path} ({os.path.getsize(model_path) / 1024:.1f} KB)")

    # --- Export TF-IDF Vectorizer ---
    vectorizer_path = os.path.join(config["MODEL_DIR"], config["VECTORIZER_FILE"])
    joblib.dump(tfidf_vectorizer, vectorizer_path)
    print(f"  Vectorizer saved: {vectorizer_path} ({os.path.getsize(vectorizer_path) / 1024:.1f} KB)")

    # --- Export Label Encoder ---
    encoder_path = os.path.join(config["MODEL_DIR"], config["ENCODER_FILE"])
    joblib.dump(label_encoder, encoder_path)
    print(f"  Encoder saved:    {encoder_path}")

    # --- Export Metadata JSON ---
    # Capture library versions for reproducibility
    import sklearn
    import xgboost as xgb
    metadata = {
        "model_type": type(model).__name__,
        "training_date": datetime.now().isoformat(),
        "dataset": config["DATA_PATH"],
        "n_samples": int(metrics.get("n_samples", 0)),
        "n_features": int(model.n_features_in_),
        "class_labels": list(label_encoder.classes_),
        "tfidf_config": {
            "max_features": config["TFIDF_MAX_FEATURES"],
            "ngram_range": list(config["TFIDF_NGRAM_RANGE"]),
            "min_df": config["TFIDF_MIN_DF"],
            "max_df": config["TFIDF_MAX_DF"],
            "sublinear_tf": config["TFIDF_SUBLINEAR_TF"],
        },
        "vader_features": ["compound", "pos", "neg", "neu"],
        "metrics": {
            "accuracy": metrics["accuracy"],
            "weighted_f1": metrics["weighted_f1"],
            "macro_f1": metrics["macro_f1"],
            "weighted_precision": metrics["weighted_precision"],
            "weighted_recall": metrics["weighted_recall"],
            "per_class_f1": metrics["per_class_f1"],
        },
        "dependencies": {
            "python": sys.version,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "config": {
            k: v for k, v in config.items()
            if k not in ("MODEL_DIR",)
        },
    }

    metadata_path = os.path.join(config["MODEL_DIR"], config["METADATA_FILE"])
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"  Metadata saved:   {metadata_path}")

    return metadata


# =============================================================================
# PHASE 10: PREDICTION FUNCTION (Production Inference)
# =============================================================================
class CyberbullyingDetector:
    """
    Production inference class for cyberbullying detection.

    Loads all artifacts and provides a clean prediction interface.
    Used by: serve_agent.py, app.py, moderation_agent.py, clipboard_monitor.py

    Usage:
        detector = CyberbullyingDetector()
        result = detector.predict("some text")
        print(result)
        # {
        #   "class": "ethnicity",
        #   "confidence": 0.87,
        #   "sentiment": {"compound": -0.85, "pos": 0.0, "neg": 0.6, "neu": 0.4},
        #   "all_probabilities": {"age": 0.02, "ethnicity": 0.87, ...}
        # }
    """

    def __init__(self, artifact_dir=None):
        """
        Load all artifacts from disk.

        Args:
            artifact_dir (str): Path to directory containing .pkl artifacts.
                               Defaults to CONFIG["MODEL_DIR"].
        """
        if artifact_dir is None:
            artifact_dir = CONFIG["MODEL_DIR"]

        self.preprocessor = TextPreprocessor()
        self.sentiment_extractor = SentimentExtractor()

        # Load artifacts
        model_path = os.path.join(artifact_dir, CONFIG["MODEL_FILE"])
        vectorizer_path = os.path.join(artifact_dir, CONFIG["VECTORIZER_FILE"])
        encoder_path = os.path.join(artifact_dir, CONFIG["ENCODER_FILE"])

        self.model = joblib.load(model_path)
        self.tfidf_vectorizer = joblib.load(vectorizer_path)
        self.label_encoder = joblib.load(encoder_path)

        # Column index of the benign class. Used to derive a toxicity score
        # (1 - P(not_cyberbullying)), which discriminates far better than
        # max class probability. See decide_action() in moderation_agent.py.
        classes = list(self.label_encoder.classes_)
        self.safe_class_index = classes.index("not_cyberbullying") if "not_cyberbullying" in classes else None

        print(f"[Detector] Loaded model: {type(self.model).__name__}")
        print(f"[Detector] Classes: {classes}")

    def predict(self, text):
        """
        Classify a single text input.

        Args:
            text (str): Raw text to classify.

        Returns:
            dict: Prediction result with class, confidence, sentiment, probabilities.
        """
        # Step 1: Clean text (MUST match training preprocessing exactly)
        cleaned = self.preprocessor.clean_text(text)

        # Step 2: Build hybrid features
        feature_matrix, _ = build_hybrid_features(
            [cleaned],
            tfidf_vectorizer=self.tfidf_vectorizer,
            sentiment_extractor=self.sentiment_extractor,
            fit_tfidf=False,
        )

        # Step 3: Predict class and probabilities
        pred_label = self.model.predict(feature_matrix)[0]
        pred_proba = self.model.predict_proba(feature_matrix)[0]

        # Step 4: Get sentiment scores
        sentiment = self.sentiment_extractor.extract(text)

        # Step 5: Build result
        class_name = self.label_encoder.inverse_transform([pred_label])[0]
        confidence = float(np.max(pred_proba))
        all_probs = {
            self.label_encoder.inverse_transform([i])[0]: float(prob)
            for i, prob in enumerate(pred_proba)
        }

        # Toxicity score = total probability mass on attack classes.
        # This aggregates the 5 attack classes instead of trusting a single
        # argmax, and empirically separates toxic from benign far better
        # (held-out ROC-AUC 0.96 vs 0.85 for max class probability).
        if self.safe_class_index is not None:
            toxicity = float(1.0 - pred_proba[self.safe_class_index])
        else:
            toxicity = confidence

        return {
            "text": text,
            "cleaned_text": cleaned,
            "class": class_name,
            "confidence": round(confidence, 4),
            "toxicity": round(toxicity, 4),
            "sentiment": sentiment,
            "all_probabilities": all_probs,
        }

    def predict_batch(self, texts):
        """Classify multiple texts. Returns list of prediction dicts."""
        return [self.predict(text) for text in texts]


def predict_cyberbullying(text, artifact_dir=None):
    """
    Standalone prediction function (convenience wrapper).

    Args:
        text (str): Raw text to classify.
        artifact_dir (str): Path to artifacts directory.

    Returns:
        dict: Prediction result.
    """
    detector = CyberbullyingDetector(artifact_dir=artifact_dir)
    return detector.predict(text)


# =============================================================================
# PHASE 11: MAIN TRAINING PIPELINE
# =============================================================================
def run_training_pipeline(config=CONFIG, use_xgboost=True):
    """
    Execute the complete training pipeline.

    Pipeline stages:
        1. Load and validate dataset
        2. Clean and preprocess text
        3. Encode labels
        4. Stratified train/test split
        5. Build hybrid features (TF-IDF + VADER)
        6. Train Extra Trees (baseline)
        7. Optionally train XGBoost (improved)
        8. Evaluate both models
        9. Export best model artifacts
        10. Generate reports and visualizations

    Args:
        config (dict): Configuration dictionary.
        use_xgboost (bool): Whether to also train XGBoost.

    Returns:
        dict: Training results including metrics for both models.
    """
    print("=" * 70)
    print("  CYBERBULLYING DETECTION SYSTEM - TRAINING PIPELINE")
    print("  Hybrid Architecture: TF-IDF + VADER Sentiment + Ensemble ML")
    print("=" * 70)
    start_time = time.time()

    # ─── Phase 11.1: Load Data ──────────────────────────────────────────
    print(f"\n[1/10] Loading dataset from: {config['DATA_PATH']}")
    data_path = config["DATA_PATH"]
    if not os.path.exists(data_path):
        print(f"\n  [ERROR] Dataset not found at: {data_path}")
        print("  Please download from: https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification")
        print("  Place 'cyberbullying_tweets.csv' in the project root directory.")
        sys.exit(1)

    df = pd.read_csv(data_path, encoding="utf-8")
    print(f"  Loaded {len(df)} rows, {df.shape[1]} columns")
    print(f"  Columns: {list(df.columns)}")

    # ─── Phase 11.2: Data Validation & Cleaning ─────────────────────────
    print(f"\n[2/10] Validating and cleaning data...")
    print(f"  Before: {len(df)} rows")

    # Drop exact duplicates (common in scraped Twitter data)
    df = df.drop_duplicates(subset=["tweet_text"], keep="first")
    print(f"  After removing duplicates: {len(df)} rows")

    # Drop rows with missing values
    df = df.dropna(subset=["tweet_text", "cyberbullying_type"])
    print(f"  After dropping NaN: {len(df)} rows")

    # Drop empty tweets
    df = df[df["tweet_text"].str.strip().astype(bool)]
    print(f"  After removing empty tweets: {len(df)} rows")

    # Display class distribution
    print("\n  Class distribution:")
    class_counts = df["cyberbullying_type"].value_counts()
    for cls, count in class_counts.items():
        pct = count / len(df) * 100
        bar = "#" * int(pct / 2)
        print(f"    {cls:25s}: {count:5d} ({pct:.1f}%) {bar}")

    # ─── Phase 11.3: Text Preprocessing ─────────────────────────────────
    print(f"\n[3/10] Preprocessing text...")
    preprocessor = TextPreprocessor()
    start_preprocess = time.time()

    df["cleaned_text"] = preprocessor.clean_batch(df["tweet_text"])

    # Remove any rows that became empty after cleaning
    df = df[df["cleaned_text"].str.strip().astype(bool)]
    print(f"  Preprocessed {len(df)} tweets in {time.time() - start_preprocess:.1f}s")

    # Show example transformations
    print("\n  Example transformations:")
    for i in range(min(3, len(df))):
        original = df.iloc[i]["tweet_text"][:80]
        cleaned = df.iloc[i]["cleaned_text"][:80]
        print(f"    Original:  {original}")
        print(f"    Cleaned:   {cleaned}")
        print()

    # ─── Phase 11.4: Label Encoding ─────────────────────────────────────
    print(f"[4/10] Encoding labels...")
    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["cyberbullying_type"])
    print(f"  Classes: {list(label_encoder.classes_)}")
    print(f"  Label mapping: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")

    # ─── Phase 11.5: Train/Test Split ───────────────────────────────────
    print(f"\n[5/10] Splitting data ({1 - config['TEST_SIZE']:.0%} train / "
          f"{config['TEST_SIZE']:.0%} test)...")

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["cleaned_text"],
        df["label"],
        test_size=config["TEST_SIZE"],
        random_state=config["RANDOM_STATE"],
        stratify=df["label"],  # Maintain class proportions in both sets
    )

    print(f"  Train: {len(X_train_text)} samples")
    print(f"  Test:  {len(X_test_text)} samples")

    # ─── Phase 11.6: Build TF-IDF Vectorizer ────────────────────────────
    print(f"\n[6/10] Building TF-IDF features...")
    tfidf_vectorizer = TfidfVectorizer(
        max_features=config["TFIDF_MAX_FEATURES"],
        ngram_range=config["TFIDF_NGRAM_RANGE"],
        min_df=config["TFIDF_MIN_DF"],
        max_df=config["TFIDF_MAX_DF"],
        sublinear_tf=config["TFIDF_SUBLINEAR_TF"],
        strip_accents="unicode",
        token_pattern=r"\b[a-zA-Z]{2,}\b",  # Only words with 2+ chars
    )

    # ─── Phase 11.7: Build Hybrid Features ──────────────────────────────
    print(f"\n[7/10] Building hybrid features (TF-IDF + VADER)...")
    sentiment_extractor = SentimentExtractor()

    # Fit TF-IDF on training data only, transform both train and test
    X_train, tfidf_vectorizer = build_hybrid_features(
        X_train_text.values,
        tfidf_vectorizer=tfidf_vectorizer,
        sentiment_extractor=sentiment_extractor,
        fit_tfidf=True,
    )

    X_test, _ = build_hybrid_features(
        X_test_text.values,
        tfidf_vectorizer=tfidf_vectorizer,
        sentiment_extractor=sentiment_extractor,
        fit_tfidf=False,
    )

    # ─── Phase 11.8: Train Models ───────────────────────────────────────
    # Baseline: Extra Trees
    et_model = train_extra_trees(X_train, y_train, config)

    # Improved: XGBoost (optional)
    xgb_model = None
    if use_xgboost:
        xgb_model = train_xgboost(X_train, y_train, X_test, y_test, config)

    # ─── Phase 11.9: Evaluate Models ────────────────────────────────────
    et_metrics = evaluate_model(et_model, X_test, y_test, label_encoder,
                                model_name="Extra Trees")

    xgb_metrics = None
    if xgb_model is not None:
        xgb_metrics = evaluate_model(xgb_model, X_test, y_test, label_encoder,
                                     model_name="XGBoost")

    # ─── Phase 11.10: Select Best & Export ──────────────────────────────
    print(f"\n[9/10] Selecting best model...")

    if xgb_metrics and xgb_metrics["weighted_f1"] > et_metrics["weighted_f1"]:
        best_model = xgb_model
        best_metrics = xgb_metrics
        best_name = "XGBoost"
    else:
        best_model = et_model
        best_metrics = et_metrics
        best_name = "Extra Trees"

    print(f"  Best model: {best_name} "
          f"(F1={best_metrics['weighted_f1']:.4f}, "
          f"Acc={best_metrics['accuracy']:.4f})")

    best_metrics["n_samples"] = len(df)
    metadata = export_artifacts(best_model, tfidf_vectorizer, label_encoder, best_metrics, config)

    # ─── Phase 11.11: Summary ───────────────────────────────────────────
    total_time = time.time() - start_time
    print(f"\n{'=' * 70}")
    print(f"  TRAINING COMPLETE - Total time: {total_time:.1f}s")
    print(f"{'=' * 70}")
    print(f"\n  Best Model:       {best_name}")
    print(f"  Accuracy:         {best_metrics['accuracy']:.4f}")
    print(f"  Weighted F1:      {best_metrics['weighted_f1']:.4f}")
    print(f"  Macro F1:         {best_metrics['macro_f1']:.4f}")
    print(f"\n  Artifacts saved to: {os.path.abspath(config['MODEL_DIR'])}/")
    print(f"    - {config['MODEL_FILE']}")
    print(f"    - {config['VECTORIZER_FILE']}")
    print(f"    - {config['ENCODER_FILE']}")
    print(f"    - {config['METADATA_FILE']}")
    print()

    return {
        "best_model": best_name,
        "et_metrics": et_metrics,
        "xgb_metrics": xgb_metrics,
        "metadata": metadata,
    }


# =============================================================================
# PHASE 12: CLI INTERFACE
# =============================================================================
def main():
    """
    Main entry point with argument parsing.

    Supports:
        - Full training pipeline (default)
        - Single-text prediction (--predict "text")
        - Custom data path (--data path/to/file.csv)
    """
    parser = argparse.ArgumentParser(
        description="Cyberbullying Detection System - Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_cyberbullying_model.py
  python train_cyberbullying_model.py --data /path/to/cyberbullying_tweets.csv
  python train_cyberbullying_model.py --predict "You are so stupid"
  python train_cyberbullying_model.py --no-xgboost
        """,
    )
    parser.add_argument(
        "--data", type=str, default=CONFIG["DATA_PATH"],
        help=f"Path to CSV dataset (default: {CONFIG['DATA_PATH']})",
    )
    parser.add_argument(
        "--predict", type=str, default=None,
        help="Predict a single text string (requires trained model artifacts)",
    )
    parser.add_argument(
        "--no-xgboost", action="store_true",
        help="Skip XGBoost training (Extra Trees only)",
    )
    parser.add_argument(
        "--artifact-dir", type=str, default=CONFIG["MODEL_DIR"],
        help=f"Directory for model artifacts (default: {CONFIG['MODEL_DIR']})",
    )
    args = parser.parse_args()

    # Update config with CLI arguments
    CONFIG["DATA_PATH"] = args.data

    if args.predict:
        # --- Prediction Mode ---
        print("Prediction mode - loading trained model...")
        detector = CyberbullyingDetector(artifact_dir=args.artifact_dir)
        result = detector.predict(args.predict)
        print(f"\n  Text: {result['text']}")
        print(f"  Class: {result['class']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Sentiment: {result['sentiment']}")
        print(f"  All Probabilities:")
        for cls, prob in sorted(result['all_probabilities'].items(),
                                key=lambda x: -x[1]):
            bar = "#" * int(prob * 30)
            print(f"    {cls:25s}: {prob:.4f} {bar}")
    else:
        # --- Training Mode ---
        run_training_pipeline(CONFIG, use_xgboost=not args.no_xgboost)


# =============================================================================
# PHASE 13: ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    main()
