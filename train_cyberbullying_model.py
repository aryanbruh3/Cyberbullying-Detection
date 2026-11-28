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
    log_loss,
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
    # Folds used to pick the winning model from the TRAIN portion. The test
    # split never takes part in model selection.
    "CV_FOLDS": 5,
    # Only needed to give XGBoost something to early-stop on.
    "VAL_SIZE": 0.15,
    "RANDOM_STATE": 42,

    # --- TF-IDF ---
    # Vocabulary is not the binding constraint at min_df=2: the corpus yields
    # ~72k word (1,2)-grams, so max_features above that changes nothing.
    "TFIDF_MAX_FEATURES": 100000,
    "TFIDF_NGRAM_RANGE": (1, 2),       # Unigrams + Bigrams
    "TFIDF_MIN_DF": 2,                  # Ignore terms appearing in <2 docs
    "TFIDF_MAX_DF": 0.95,              # Ignore terms in >95% of docs
    "TFIDF_SUBLINEAR_TF": True,        # Apply sublinear TF scaling (1 + log(tf))
    # Character n-gram branch: character_wb (3,5) recovers misspellings,
    # elongation and obfuscation that the word tokenizer throws away. Worth
    # +0.001 acc / +0.011 F1 on other_cyberbullying in cross-validation.
    "TFIDF_USE_CHAR": True,
    "TFIDF_CHAR_NGRAM_RANGE": (3, 5),
    "TFIDF_CHAR_MAX_FEATURES": 30000,
    "TFIDF_CHAR_MIN_DF": 3,
    "TFIDF_CHAR_MAX_DF": 0.999,
    # Token pattern must admit the "_NEG" suffixed negation-scope tokens.
    "TFIDF_TOKEN_PATTERN": r"\b[a-zA-Z][a-zA-Z_]+\b",
    # Score VADER on the lightly-normalized raw tweet (caps/emoji/"!!!")
    # rather than on the lemmatized lowercase TF-IDF text.
    "USE_SENTIMENT_TEXT": True,
    # Emit "_NEG"-suffixed copies of tokens following a negation word.
    "MARK_NEGATION": True,
    "NEGATION_SCOPE": 3,

    # --- Model (Extra Trees - Baseline) ---
    "ET_N_ESTIMATORS": 100,
    "ET_MAX_DEPTH": None,              # Let nodes expand until pure
    "ET_MIN_SAMPLES_SPLIT": 2,
    "ET_MIN_SAMPLES_LEAF": 1,
    "ET_CLASS_WEIGHT": "balanced",     # Handle class imbalance
    "ET_N_JOBS": -1,                   # Use all CPU cores

    # --- Model (XGBoost - Improved) ---
    # Measured at the production feature width (36.8k x 121k sparse): one
    # 300-tree depth-8 fit costs >17 min against 70s for the logistic
    # regression, and it scored below both linear models in cross-validation.
    # Kept, tuned and wired up, but off the default candidate path: set
    # ENABLE_XGBOOST_CANDIDATE=True to re-measure.
    "ENABLE_XGBOOST_CANDIDATE": False,
    "XGB_N_ESTIMATORS": 300,
    "XGB_MAX_DEPTH": 8,
    "XGB_LEARNING_RATE": 0.1,
    "XGB_SUBSAMPLE": 0.8,
    "XGB_COLSAMPLE_BYTREE": 0.8,
    "XGB_MIN_CHILD_WEIGHT": 3,
    "XGB_GAMMA": 0.1,
    "XGB_REG_ALPHA": 0.1,
    "XGB_REG_LAMBDA": 1.0,
    "XGB_EARLY_STOPPING": 40,

    # --- Model (Linear SVM) ---
    # C below 1 wins: the 122k-feature space overfits above ~0.5.
    "SVC_C": 0.25,
    "SVC_CLASS_WEIGHT": None,   # dataset is class-balanced; see compare_models

    # --- Model (Logistic Regression) ---
    "LR_C": 1.0,
    # class_weight="balanced" is close to a no-op on this balanced corpus, but
    # it gives the best macro F1 in cross-validation because it trades a
    # little precision on not_cyberbullying for recall on other_cyberbullying.
    "LR_CLASS_WEIGHT": "balanced",

    # --- Hybrid ensemble ---
    # Implemented (SoftVotingEnsemble) and cross-validated. Off by default:
    # it ties the single logistic regression on classification while roughly
    # doubling the probability error, because LinearSVC has to be converted
    # from margins with a softmax. Enable with ENABLE_ENSEMBLE=True.
    "ENABLE_ENSEMBLE": False,
    # Members and weights are chosen by out-of-fold cross-validation on the
    # train split (see optimize_model.py); the test set is never consulted.
    "ENSEMBLE_MEMBERS": ["LinearSVC", "Logistic Regression"],
    "ENSEMBLE_WEIGHTS": [0.4, 0.6],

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

# Typographic characters that carry no modelling signal but would otherwise
# destroy token structure. Twitter text is full of curly quotes (U+2019),
# which is fatal for contraction handling: "don’t" is not "don't".
_UNICODE_MAP = {
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2032": "'", "\u2033": '"',
    "\u2013": "-", "\u2014": "-", "\u2012": "-", "\u2015": "-", "\u2212": "-",
    "\u2026": "...",
    "\u00a0": " ", "\u2007": " ", "\u202f": " ", "\u2009": " ", "\u200b": "",
    "\ufe0f": "", "\ufe0e": "", "\u200d": "", "\u2764\ufe0f": " love",
}

# Contractions whose negation or auxiliary sense must survive preprocessing.
# The legacy pipeline stripped the apostrophe, turning "don't" into "don t"
# and "can't" into "can t", which destroys negation entirely.
_NEGATIVE_CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "can not", "cant": "can not", "won't": "will not",
    "shan't": "shall not", "ain't": "is not", "aren't": "are not",
    "wasn't": "was not", "weren't": "were not", "isn't": "is not",
    "hasn't": "has not", "haven't": "have not", "hadn't": "had not",
    "shouldn't": "should not", "wouldn't": "would not",
    "couldn't": "could not", "mustn't": "must not",
    "mightn't": "might not", "needn't": "need not",
    "daren't": "dare not", "oughtn't": "ought not",
}

# Positive contractions. Generic rules cover most of these; the irregulars
# are listed so they are not mis-expanded by the fallback patterns.
_POSITIVE_CONTRACTIONS = {
    "i'm": "i am", "y'all": "you all", "let's": "let us",
    "gonna": "going to", "gotta": "got to", "wanna": "want to",
    "gotcha": "got you", "lemme": "let me", "gimme": "give me",
    "dunno": "do not know", "cuz": "because", "cos": "because",
    "u": "you", "ur": "your", "r": "are", "n": "and",
    "lmao": "laugh", "lmfao": "laugh", "bruh": "wow",
}

# Emoticons that carry sentiment the word tokenizer would otherwise delete.
_EMOTICON_MAP = {
    ":)": " smile", ":-)": " smile", ":]": " smile", "=]": " smile",
    ":d": " smile", ":-d": " smile", ":p": " smile", ";)": " wink",
    ";-)": " wink", ":o": " surprise", ":o)": " surprise",
    ":(": " sad", ":-(": " sad", ":[": " sad", ":{": " sad",
    ":|": " sad", ":/": " sad", ":'(": " cry", ":,(": " cry",
    ">:(": " angry", ">:[": " angry", ">:-(": " angry",
    ">:)": " evil", ">:]": " evil", "o_o": " wow", "o_o)": " wow",
    "<3": " love", "</3": " heartbroken",
}

# Common single-codepoint emoji mapped to plain words so that both TF-IDF and
# VADER can use them. VADER's lexicon only knows a fraction of the emoji in
# this dataset. Single codepoints only, so str.translate() can be used.
_EMOJI_MAP = {
    "\U0001F602": " laugh", "\U0001F923": " laugh", "\U0001F92A": " laugh",
    "\U0001F603": " laugh", "\U0001F604": " laugh", "\U0001F605": " laugh",
    "\U0001F606": " laugh", "\U0001F607": " laugh", "\U0001F609": " laugh",
    "\U0001F60A": " love", "\U0001F618": " love", "\U0001F617": " love",
    "\U0001F61B": " love", "\U0001F495": " love", "\U0001F496": " love",
    "\U0001F621": " angry rage", "\U0001F620": " angry rage",
    "\U0001F624": " angry rage", "\U0001F608": " angry",
    "\U0001F47F": " angry", "\U0001F4A2": " angry", "\U0001F440": " angry",
    "\U0001F92C": " angry", "\U0001F594": " angry", "\U0001F62C": " disgusted",
    "\U0001F912": " sick", "\U0001F635": " dead", "\U0001F480": " dead",
    "\u2620": " dead", "\u2622": " radiation", "\U0001F52C": " explosive",
    "\U0001F4A3": " bomb", "\U0001F4A5": " bomb", "\U0001F622": " cry",
    "\U0001F62D": " cry", "\U0001F62E": " cry", "\U0001F631": " scream",
    "\U0001F4A9": " poop", "\U0001F921": " clown", "\U0001F914": " thinking",
    "\U0001F928": " thinking", "\U0001F610": " unsure", "\U0001F644": " eyeroll",
    "\U0001F44D": " like", "\U0001F44E": " dislike", "\U0001F525": " fire",
    "\U0001F4A8": " fast", "\U0001F680": " rocket", "\U0001F3F3": " flag",
    "\U0001F3F4": " flag", "\U0001F60E": " cool", "\U0001F44C": " ok",
    "\U0001F48B": " kiss", "\U0001F926": " facepalm", "\U0001F64F": " pray",
    "\U0001F4AA": " strong", "\U0001F44F": " clapping", "\U0001F937": " shrug",
    "\U0001F44B": " wave", "\U0001F4A4": " poop", "\U0001F921": " clown",
    "\u2764": " love", "\u2665": " love", "\u2661": " love", "\u263A": " happy",
    "\u2639": " sad", "\u2620\ufe0f": " dead",
}
_EMOJI_MAP = {k: v for k, v in _EMOJI_MAP.items() if len(k) == 1}

# Tokens that must not be lemmatized: their inflection carries negation or
# copular meaning, and WordNet would map e.g. "is" -> "be", "has" -> "have".
_PROTECTED_TOKENS = {
    "not", "no", "never", "nor", "neither", "none", "nothing", "nobody",
    "none", "cannot", "without", "am", "is", "are", "was", "were", "be",
    "been", "being", "do", "does", "did", "done", "have", "has", "had",
    "can", "could", "will", "would", "shall", "should", "must", "may",
    "might", "need", "ought",
}

# Negation words used to build the "_NEG"-suffixed scope features. A negated
# insult ("you are NOT stupid") is the single most common source of
# not_cyberbullying / other_cyberbullying confusion.
_NEGATION_WORDS = {
    "not", "no", "never", "nor", "neither", "nothing", "nobody", "none",
    "cannot", "without", "aint", "dont", "doesnt", "didnt", "isnt", "arent",
    "wasnt", "werent", "hasnt", "havent", "hadnt", "wont", "cant", "shouldnt",
    "wouldnt", "couldnt", "mustnt",
}


class TextPreprocessor:
    """
    Production-grade text preprocessor for tweet data.

    Pipeline (v2, order matters):
        1. Unicode / typographic normalization (curly quotes -> ASCII)
        2. HTML entity unescaping ("&amp;" -> "and", 2.2k rows affected)
        3. Lowercase normalization
        4. URL and @mention removal
        5. Hashtag symbol removal (word retained)
        6. Emoticon and emoji -> word mapping (semantics VADER and TF-IDF
           can both use, instead of silent deletion)
        7. Contraction expansion with explicit negation preservation
        8. Repeated-character collapsing ("stuuuupid" -> "stupid")
        9. Negation-scope marking ("not stupid" -> "not stupid not_NEG stupid_NEG")
       10. Non-alphabetic removal and whitespace collapsing
       11. POS-aware lemmatization with negation/auxiliary tokens protected

    IMPORTANT: This preprocessor must be applied identically across ALL
    modules (training, inference, API, extension) to prevent feature skew.
    """

    def __init__(self, mark_negation=True, negation_scope=3):
        """
        Args:
            mark_negation (bool): Emit "_NEG"-suffixed copies of tokens that
                fall inside a negation scope. Lets a linear model learn that
                "not stupid" differs from "stupid".
            negation_scope (int): How many tokens after a negation marker get
                the "_NEG" suffix.
        """
        self.lemmatizer = WordNetLemmatizer()
        self.mark_negation = mark_negation
        self.negation_scope = negation_scope

        # Pre-compile regex patterns for performance (avoids re-compilation)
        self._re_url = re.compile(
            r"http[s]?://"           # Match http:// or https://
            r"(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|"  # URL characters
            r"(?:%[0-9a-fA-F][0-9a-fA-F]))+",             # URL-encoded chars
            re.IGNORECASE,
        )
        self._re_mention = re.compile(r"@\w+")            # @username patterns
        self._re_hashtag = re.compile(r"#(\w+)")          # #hashtag patterns
        self._re_non_alpha = re.compile(r"[^a-zA-Z\s]")  # Non-alpha characters
        self._re_whitespace = re.compile(r"\s+")          # Multiple whitespace
        self._re_repeat = re.compile(r"([a-z])\1{2,}")    # stuuuupid -> stupid

        # Contraction handling, applied after unicode normalization.
        self._re_neg_contraction = re.compile(
            r"\b(" + "|".join(sorted(_NEGATIVE_CONTRACTIONS, key=len, reverse=True))
            + r")\b"
        )
        self._re_pos_contraction = re.compile(
            r"\b(" + "|".join(sorted(_POSITIVE_CONTRACTIONS, key=len, reverse=True))
            + r")\b"
        )
        self._re_nt = re.compile(r"\b(\w+)n't\b")             # generic n't
        self._re_poss = re.compile(r"\b(\w+)'s\b")           # 's
        self._re_will = re.compile(r"\b(\w+)'ll\b")          # 'll
        self._re_surprise = re.compile(r"\b(\w+)'re\b")      # 're
        self._re_ve = re.compile(r"\b(\w+)'ve\b")            # 've
        self._re_had = re.compile(r"\b(\w+)'d\b")            # 'd
        self._re_am = re.compile(r"\b(\w+)'m\b")             # 'm
        self._re_bare_apos = re.compile(r"'")                # leftovers

        # Longest-first so that ":-)" wins over ":)"-style prefixes.
        self._re_emoticon = re.compile(
            "|".join(re.escape(k) for k in
                     sorted(_EMOTICON_MAP, key=len, reverse=True))
        )
        self._emoji_keys = sorted(_EMOJI_MAP, key=len, reverse=True)
        self._translate_emoji = {ord(k): v for k, v in _EMOJI_MAP.items()}

    # ── Normalization helpers ─────────────────────────────────────────
    def _normalize_unicode(self, text):
        """Fold typographic characters to ASCII so regexes see plain text."""
        if any(ch in text for ch in _UNICODE_MAP):
            text = "".join(_UNICODE_MAP.get(ch, ch) for ch in text)
        return text

    @staticmethod
    def _unescape_html(text):
        """Turn "&amp;" into "&" so the token survives non-alpha stripping."""
        if "&" in text:
            import html as _html
            text = _html.unescape(text)
        return text

    def _expand_contractions(self, text):
        """
        Expand contractions BEFORE punctuation removal so that negation and
        auxiliary meaning survive. Legacy behaviour deleted the apostrophe
        outright, producing "don t" / "can t".
        """
        text = self._re_neg_contraction.sub(
            lambda m: _NEGATIVE_CONTRACTIONS[m.group(1)], text)
        text = self._re_pos_contraction.sub(
            lambda m: _POSITIVE_CONTRACTIONS[m.group(1)], text)
        text = self._re_nt.sub(r"\1 not", text)
        text = self._re_poss.sub(r"\1 is", text)
        text = self._re_will.sub(r"\1 will", text)
        text = self._re_surprise.sub(r"\1 are", text)
        text = self._re_ve.sub(r"\1 have", text)
        text = self._re_had.sub(r"\1 would", text)
        text = self._re_am.sub(r"\1 am", text)
        text = self._re_bare_apos.sub("", text)
        return text

    def _collapse_repeats(self, text):
        """Collapse 3+ repeated letters: "sooooo" -> "so", "stuuupid" -> "stupid"."""
        return self._re_repeat.sub(r"\1", text)

    def _map_symbols(self, text):
        """Replace emoticons and emoji with word tokens."""
        if ":" in text:
            text = self._re_emoticon.sub(
                lambda m: _EMOTICON_MAP[m.group(0)], text)
        if any(ord(ch) > 0x2000 for ch in text):
            text = text.translate(self._translate_emoji)
        return text

    def _mark_negation_scope(self, text):
        """
        Emit suffixed copies of tokens inside a negation window.

        "you are not stupid" -> "you are not stupid not_NEG stupid_NEG"

        Word order is preserved and the base tokens are kept, so this only
        ADDS features: it cannot remove signal the base model relied on.
        """
        tokens = text.split()
        out = list(tokens)
        scope = self.negation_scope
        for i, tok in enumerate(tokens):
            if tok in _NEGATION_WORDS:
                for j in range(i + 1, min(i + 1 + scope, len(tokens))):
                    out.append(tokens[j] + "_NEG")
        return " ".join(out)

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

    def sentiment_text(self, text):
        """
        Build the text handed to VADER.

        VADER is a lexicon model tuned on RAW social media: it scores ALL CAPS
        emphasis, "!!!", emoji and emoticons. Feeding it lemmatized lowercase
        text throws that away. So sentiment features use this lighter view of
        the tweet - normalized, de-noised, emoji/emoticon expanded, but
        un-lemmatized and with case preserved.

        Args:
            text (str): Raw tweet text.

        Returns:
            str: Light-normalized text for VADER scoring.
        """
        if not isinstance(text, str) or not text.strip():
            return ""
        text = self._normalize_unicode(text)
        text = self._unescape_html(text)
        text = self._re_url.sub(" ", text)
        text = self._re_mention.sub(" ", text)
        text = self._re_hashtag.sub(r" \1 ", text)
        text = self._map_symbols(text)
        text = self._collapse_repeats(text)
        return text

    def _lemmatize(self, text):
        """
        POS-aware lemmatization with negation/auxiliary tokens protected.

        WordNet would otherwise map "is" -> "be" and "has" -> "have", which
        distorts negated statements ("is not stupid" -> "be not stupid").
        """
        if not text:
            return text
        try:
            tokens = text.split()
            pos_tags = nltk.pos_tag(tokens)
            out = []
            for token, pos in pos_tags:
                if token in _PROTECTED_TOKENS or token.endswith("_neg"):
                    out.append(token)
                else:
                    out.append(
                        self.lemmatizer.lemmatize(token, self._get_wordnet_pos(pos))
                    )
            return " ".join(out)
        except Exception:
            # Fallback: skip lemmatization if POS tagging fails
            return " ".join(
                self.lemmatizer.lemmatize(t) if t not in _PROTECTED_TOKENS else t
                for t in text.split()
            )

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

        # Step 1: Fold typographic characters so "don’t" is "don't"
        text = self._normalize_unicode(text)

        # Step 2: HTML entities ("&amp;" -> "&") before punctuation stripping
        text = self._unescape_html(text)

        # Step 3: Lowercase (critical for TF-IDF consistency)
        text = text.lower()

        # Step 4: Remove URLs (no semantic value for classification)
        text = self._re_url.sub(" ", text)

        # Step 5: Remove @mentions (user-specific, not generalizable)
        text = self._re_mention.sub(" ", text)

        # Step 6: Strip hashtag symbol, keep the word
        text = self._re_hashtag.sub(r" \1 ", text)

        # Step 7: Emoticons and emoji -> word tokens (was: silently deleted)
        text = self._map_symbols(text)

        # Step 8: Expand contractions, preserving negation
        text = self._expand_contractions(text)

        # Step 9: Collapse elongated emphasis ("stuuuupid" -> "stupid")
        text = self._collapse_repeats(text)

        # Step 10: Remove all remaining non-alphabetic characters
        text = self._re_non_alpha.sub(" ", text)

        # Step 11: Collapse multiple whitespace into single spaces
        text = self._re_whitespace.sub(" ", text).strip()

        # Step 12: Add negation-scope features (additive, never destructive)
        if self.mark_negation:
            text = self._mark_negation_scope(text)

        # Step 13: Lemmatize with POS tagging for context-aware reduction
        text = self._lemmatize(text)

        return self._re_whitespace.sub(" ", text).strip()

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
                          fit_tfidf=False, sentiment_texts=None, verbose=True):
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

    `tfidf_vectorizer` may be a SINGLE TfidfVectorizer (legacy, word-level
    only) or a LIST of vectorizers, which are fitted/hstacked in order. The
    list form supports the word-level + character-level union that captures
    misspellings and obfuscation ("st00pid", "s t u p i d") which a word
    tokenizer cannot see.

    `sentiment_texts` optionally supplies the text handed to VADER. VADER is
    tuned on raw social media (caps, "!!!", emoji), so scoring it on the
    lightly-normalized raw tweet beats scoring the lemmatized lowercase text.
    Defaults to None, which scores `texts` exactly as before.

    Args:
        texts: Cleaned text data.
        tfidf_vectorizer: Pre-fitted TfidfVectorizer or list thereof.
        sentiment_extractor: SentimentExtractor instance.
        fit_tfidf (bool): Whether to fit TF-IDF on this data.
        sentiment_texts: Optional text list for VADER (defaults to `texts`).
        verbose (bool): Print per-branch shape/progress logs. Inference passes
            False so a single-text request does not emit five log lines.

    Returns:
        tuple: (feature_matrix, tfidf_vectorizer)
    """
    if sentiment_extractor is None:
        sentiment_extractor = SentimentExtractor()

    vectorizers = (list(tfidf_vectorizer)
                   if isinstance(tfidf_vectorizer, (list, tuple))
                   else [tfidf_vectorizer])

    # --- TF-IDF Features (one or more branches, hstacked in order) ---
    blocks = []
    for vec in vectorizers:
        if fit_tfidf:
            # Fit on training data only to prevent data leakage
            block = vec.fit_transform(texts)
            if verbose:
                print(f"  [TF-IDF] Fitted on {len(texts)} documents, "
                      f"vocabulary size: {len(vec.vocabulary_)}")
        else:
            # Transform using pre-fitted vectorizer (test/inference)
            block = vec.transform(texts)
            if verbose:
                print(f"  [TF-IDF] Transformed {len(texts)} documents")
        blocks.append(block)

    tfidf_matrix = blocks[0] if len(blocks) == 1 else hstack(blocks)

    # --- VADER Sentiment Features ---
    sentiment_input = texts if sentiment_texts is None else sentiment_texts
    sentiment_df = sentiment_extractor.extract_batch(sentiment_input)
    if verbose:
        _std = sentiment_df["compound"].std()
        print(f"  [VADER]  Extracted sentiment for {len(sentiment_df)} documents")
        print(f"           Mean compound: {sentiment_df['compound'].mean():.4f}, "
              f"Std: {0.0 if pd.isna(_std) else _std:.4f}")

    # --- Combine: Stack sparse TF-IDF with dense sentiment scores ---
    # Convert sentiment to sparse matrix for efficient horizontal stacking
    sentiment_sparse = csr_matrix(sentiment_df.values)
    hybrid_matrix = hstack([tfidf_matrix, sentiment_sparse])

    if verbose:
        print(f"  [Hybrid] Final feature matrix: {hybrid_matrix.shape[0]} samples "
              f"x {hybrid_matrix.shape[1]} features")

    return hybrid_matrix, tfidf_vectorizer


def make_vectorizers(config=CONFIG):
    """
    Build the TF-IDF branch(es) described by CONFIG.

    Returns a single TfidfVectorizer when the character branch is disabled
    (legacy behaviour, byte-identical artifact layout) or a list
    [word_vectorizer, char_vectorizer] when it is enabled.

    Args:
        config (dict): Configuration dictionary.

    Returns:
        TfidfVectorizer | list[TfidfVectorizer]
    """
    word = TfidfVectorizer(
        max_features=config["TFIDF_MAX_FEATURES"],
        ngram_range=config["TFIDF_NGRAM_RANGE"],
        min_df=config["TFIDF_MIN_DF"],
        max_df=config["TFIDF_MAX_DF"],
        sublinear_tf=config["TFIDF_SUBLINEAR_TF"],
        strip_accents="unicode",
        token_pattern=config["TFIDF_TOKEN_PATTERN"],
    )
    if not config.get("TFIDF_USE_CHAR", False):
        return word

    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=config["TFIDF_CHAR_NGRAM_RANGE"],
        max_features=config["TFIDF_CHAR_MAX_FEATURES"],
        min_df=config["TFIDF_CHAR_MIN_DF"],
        max_df=config["TFIDF_CHAR_MAX_DF"],
        sublinear_tf=config["TFIDF_SUBLINEAR_TF"],
    )
    return [word, char]


def _prepare_refit(estimator):
    """
    Return an unfitted clone of `estimator`, safe to refit without a
    validation set.

    XGBoost is the only candidate that needs adjusting: when it was fitted
    with early stopping, `best_iteration` is the capacity that was actually
    justified. Refitting on the full training split must keep that tree count
    but drop the callback, because there is no validation set left to stop on.
    """
    from sklearn.base import clone

    est = clone(estimator)
    if type(est).__name__ == "XGBClassifier" and \
            getattr(est, "early_stopping_rounds", None):
        best_iteration = getattr(estimator, "best_iteration", None)
        if best_iteration is not None:
            est.set_params(n_estimators=int(best_iteration) + 1)
        est.set_params(early_stopping_rounds=None)
    return est


def refit_for_full_train(model, X, y):
    """
    Refit a selected candidate on the complete training split.

    Candidates are first fitted on the 85% inner-fit portion so they can be
    compared on the inner validation split. The winner is then refitted here
    on 100% of the training data before the single test evaluation.

    Args:
        model: Fitted (or fitted-on-inner-split) candidate estimator.
        X: Full training feature matrix.
        y: Full training labels.

    Returns:
        A new estimator fitted on (X, y).
    """
    if isinstance(model, SoftVotingEnsemble):
        members = [_prepare_refit(m) for m in model.estimators]
        return SoftVotingEnsemble(
            members, weights=model.weights,
            softmax_temperature=model.softmax_temperature,
        ).fit(X, y)

    est = _prepare_refit(model)
    est.fit(X, y)
    return est


def cross_validate_candidates(factories, X, y, config=CONFIG):
    """
    Score every candidate with stratified K-fold CV on the training split.

    Metrics are computed from pooled out-of-fold predictions rather than
    fold-averaged, which keeps the class counts comparable across folds and
    matches how the candidates were compared during optimization.

    Args:
        factories (dict): name -> zero-argument callable returning an
            unfitted estimator.
        X: Training feature matrix.
        y: Training labels.
        config: Configuration dictionary.

    Returns:
        dict: name -> {"accuracy", "weighted_f1", "macro_f1", "log_loss"}.
    """
    from sklearn.model_selection import StratifiedKFold

    n_classes = len(CLASS_LABELS)
    y = np.asarray(y)
    splitter = StratifiedKFold(n_splits=config["CV_FOLDS"], shuffle=True,
                               random_state=config["RANDOM_STATE"])
    scores = {}

    for name, factory in factories.items():
        t0 = time.time()
        oof_pred = np.empty(len(y), dtype=int)
        oof_proba = np.zeros((len(y), n_classes))
        has_proba = False
        for tr, va in splitter.split(X, y):
            model = factory()
            if type(model).__name__ == "XGBClassifier" and \
                    getattr(model, "early_stopping_rounds", None):
                model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])],
                          verbose=False)
            else:
                model.fit(X[tr], y[tr])
            oof_pred[va] = model.predict(X[va])
            if hasattr(model, "predict_proba"):
                oof_proba[va] = model.predict_proba(X[va])
                has_proba = True
        # A candidate that cannot produce probabilities gets no log loss, so
        # it cannot win the calibration tie-break.
        ll = (float(log_loss(y, oof_proba, labels=list(range(n_classes))))
              if has_proba else None)
        scores[name] = {
            "accuracy": float(accuracy_score(y, oof_pred)),
            "weighted_f1": float(f1_score(y, oof_pred, average="weighted")),
            "macro_f1": float(f1_score(y, oof_pred, average="macro")),
            "log_loss": ll,
            "fit_seconds": round(time.time() - t0, 1),
        }
        print(f"  {name:22s} cv_acc={scores[name]['accuracy']:.4f} "
              f"cv_wF1={scores[name]['weighted_f1']:.4f} "
              f"cv_mF1={scores[name]['macro_f1']:.4f} "
              f"cv_logloss={'n/a' if ll is None else format(ll, '.4f')} "
              f"({scores[name]['fit_seconds']:.0f}s)")

    return scores


def select_best_candidate(scores, noise_band=0.002):
    """
    Pick a deployment model from validation scores.

    The rule, in order:
        1. Highest weighted F1.
        2. Among candidates within `noise_band` of that best score (0.002 is
           below the standard error of a ~37k-row validation set, so
           differences inside it are not real), highest macro F1 - this is
           what keeps `not_cyberbullying` and `other_cyberbullying` from being
           sacrificed for the four easy classes.
        3. Remaining ties go to the better-calibrated probabilities (lower
           log loss). The moderation policy acts on absolute thresholds over
           `toxicity`, so probability quality is part of model quality here,
           not a secondary concern.

    Args:
        scores (dict): name -> {"weighted_f1", "macro_f1", ["log_loss"]}.
        noise_band (float): F1 tolerance treated as a tie.

    Returns:
        str: Name of the selected candidate.
    """
    best_w = max(s["weighted_f1"] for s in scores.values())
    shortlist = [k for k, s in scores.items()
                 if s["weighted_f1"] >= best_w - noise_band]
    best_m = max(scores[k]["macro_f1"] for k in shortlist)
    shortlist = [k for k in shortlist
                 if scores[k]["macro_f1"] >= best_m - 1e-9]
    if len(shortlist) == 1:
        return shortlist[0]

    def _loss(name):
        value = scores[name].get("log_loss")
        return float("inf") if value is None else value

    return min(shortlist, key=_loss)


# =============================================================================
# PHASE 7: MODEL TRAINING
# =============================================================================
class SoftVotingEnsemble:
    """
    Weighted soft-voting ensemble over heterogeneous classifiers.

    Why an ensemble here: the linear models (LinearSVC / LogisticRegression)
    dominate on sparse TF-IDF, while XGBoost contributes non-linear
    interactions that a linear model cannot express. Their errors are
    partially decorrelated, so a weighted vote of their probabilities beats
    either family alone.

    Exposes the exact estimator surface the rest of the project relies on:
        fit / predict / predict_proba / classes_ / n_features_in_

    Members without predict_proba (e.g. LinearSVC) are converted with a
    softmax over decision_function. That is a strictly increasing function of
    the decision values, so argmax is unchanged and the member's own accuracy
    is preserved; it only affects how its votes are weighted against the
    probabilistic members.

    Must stay importable from this module: artifacts are pickled by reference.
    """

    def __init__(self, estimators, weights=None, softmax_temperature=1.0):
        """
        Args:
            estimators (list): Fitted-ready classifiers sharing one feature space.
            weights (list): Non-negative member weights; normalized internally.
                Defaults to uniform.
            softmax_temperature (float): Divisor on decision_function before
                softmax. 1.0 = plain softmax.
        """
        self.estimators = list(estimators)
        if weights is None:
            weights = [1.0] * len(self.estimators)
        weights = np.asarray(weights, dtype=np.float64)
        if weights.sum() <= 0:
            raise ValueError("weights must contain at least one positive value")
        self.weights = weights / weights.sum()
        self.softmax_temperature = softmax_temperature

    # -- sklearn surface -------------------------------------------------
    @property
    def classes_(self):
        return self.estimators[0].classes_

    @property
    def n_features_in_(self):
        return getattr(self.estimators[0], "n_features_in_", None)

    def fit(self, X, y):
        # Refit fresh copies so the ensemble never aliases, and in particular
        # never re-runs, estimators that were already fitted for the
        # inner-split comparison.
        self.estimators = [_prepare_refit(est) for est in self.estimators]
        for est in self.estimators:
            est.fit(X, y)
        return self

    def _member_proba(self, est, X):
        if hasattr(est, "predict_proba"):
            return np.asarray(est.predict_proba(X), dtype=np.float64)
        dec = np.asarray(est.decision_function(X), dtype=np.float64)
        if dec.ndim == 1:
            dec = np.column_stack([-dec, dec])
        dec = dec / self.softmax_temperature
        e = np.exp(dec - dec.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        """Weighted average of the member probability matrices."""
        total = None
        for w, est in zip(self.weights, self.estimators):
            p = self._member_proba(est, X) * w
            total = p if total is None else total + p
        total = np.clip(total, 1e-12, None)
        return total / total.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def __getattr__(self, item):
        # Delegate anything else (feature_importances_, best_iteration, ...)
        # to the first estimator so callers keep working.
        if item.startswith("_") or "estimators" not in self.__dict__:
            raise AttributeError(item)
        return getattr(self.estimators[0], item)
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
        tree_method="hist",
        # Early stopping on the caller-provided validation split. That split
        # comes from the TRAIN portion only - the test set is never used for
        # fitting decisions.
        early_stopping_rounds=(config["XGB_EARLY_STOPPING"]
                              if (X_val is not None and y_val is not None)
                              else None),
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
    if hasattr(model, "best_iteration") and model.best_iteration is not None:
        print(f"  Best iteration: {model.best_iteration} "
              f"(early stopping on the inner validation split)")

    return model


def train_linear_svc(X_train, y_train, config=CONFIG):
    """
    Train a Linear SVM.

    On sparse TF-IDF features a linear SVM is the strongest single model in
    this family: the data is ~46k x (word + char n-grams), almost entirely
    linear-separable per class, and the hinge loss avoids the miscalibration
    that a tree ensemble suffers on high-dimensional sparse input.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels (integer-encoded).
        config: Configuration dictionary.

    Returns:
        LinearSVC: Trained model.
    """
    from sklearn.svm import LinearSVC

    print("\n" + "=" * 60)
    print("PHASE 7C: Training Linear SVM (LinearSVC)")
    print("=" * 60)

    model = LinearSVC(
        C=config["SVC_C"],
        class_weight=config.get("SVC_CLASS_WEIGHT"),
        dual="auto",
        max_iter=3000,
        random_state=config["RANDOM_STATE"],
    )

    start_time = time.time()
    model.fit(X_train, y_train)
    print(f"  LinearSVC trained in {time.time() - start_time:.2f}s")
    print(f"  C={model.C}, n_features={model.n_features_in_}, "
          f"n_iter={getattr(model, 'n_iter_', 'N/A')}")

    return model


def train_logistic_regression(X_train, y_train, config=CONFIG):
    """
    Train a multinomial Logistic Regression.

    Same inductive bias as the SVM (linear, L2-regularized) but it natively
    produces calibrated probabilities, which the toxicity score in
    CyberbullyingDetector depends on.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        config: Configuration dictionary.

    Returns:
        LogisticRegression: Trained model.
    """
    from sklearn.linear_model import LogisticRegression

    print("\n" + "=" * 60)
    print("PHASE 7D: Training Logistic Regression")
    print("=" * 60)

    model = LogisticRegression(
        C=config["LR_C"],
        max_iter=2000,
        solver="lbfgs",
        class_weight=config.get("LR_CLASS_WEIGHT"),
        n_jobs=config["ET_N_JOBS"],
        random_state=config["RANDOM_STATE"],
    )

    start_time = time.time()
    model.fit(X_train, y_train)
    print(f"  LogisticRegression trained in {time.time() - start_time:.2f}s")
    print(f"  C={model.C}, n_features={model.n_features_in_}")

    return model


def train_ensemble(members, weights, X_train, y_train, config=CONFIG):
    """
    Train the hybrid ensemble (soft voting over the candidate models).

    Members see the same hybrid feature matrix, so the ensemble costs one
    forward pass per member at inference: a linear SVM decision + a softmax,
    a multinomial logistic regression and the XGBoost softprob output.
    Weights come from out-of-fold cross-validation (see optimize_model.py),
    never from the test split.

    Args:
        members (list): Estimators to combine.
        weights (list): Relative vote weights (normalized internally).
        X_train: Training feature matrix.
        y_train: Training labels.
        config: Configuration dictionary.

    Returns:
        SoftVotingEnsemble: Trained ensemble.
    """
    print("\n" + "=" * 60)
    print("PHASE 7E: Training Soft Voting Ensemble")
    print("=" * 60)

    model = SoftVotingEnsemble(members, weights=weights)
    start_time = time.time()
    model.fit(X_train, y_train)
    print(f"  Ensemble trained in {time.time() - start_time:.2f}s")
    print(f"  members={[type(m).__name__ for m in members]}, "
          f"weights={np.round(model.weights, 3).tolist()}")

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
            "token_pattern": config["TFIDF_TOKEN_PATTERN"],
            "char_branch": bool(config.get("TFIDF_USE_CHAR", False)),
            "char_ngram_range": list(config["TFIDF_CHAR_NGRAM_RANGE"]),
            "char_max_features": config["TFIDF_CHAR_MAX_FEATURES"],
            "char_min_df": config["TFIDF_CHAR_MIN_DF"],
        },
        "preprocessing": {
            "mark_negation": config.get("MARK_NEGATION", True),
            "negation_scope": config.get("NEGATION_SCOPE", 3),
            "vader_input": ("light_normalized_raw" if config.get(
                "USE_SENTIMENT_TEXT", True) else "cleaned_text"),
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

        # Preprocessor settings are read from CONFIG so training and inference
        # can never drift: a mismatch here is silent feature skew.
        self.preprocessor = TextPreprocessor(
            mark_negation=CONFIG.get("MARK_NEGATION", True),
            negation_scope=CONFIG.get("NEGATION_SCOPE", 3),
        )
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

        # Step 2: Build hybrid features.
        # VADER scores the lightly-normalized raw tweet, not the lemmatized
        # TF-IDF text, so it keeps the caps/emoji/"!!!" signal it is tuned on.
        feature_matrix, _ = build_hybrid_features(
            [cleaned],
            tfidf_vectorizer=self.tfidf_vectorizer,
            sentiment_extractor=self.sentiment_extractor,
            fit_tfidf=False,
            sentiment_texts=[self.preprocessor.sentiment_text(text)],
            verbose=False,
        )

        # Step 3: Predict class and probabilities
        pred_label = self.model.predict(feature_matrix)[0]
        pred_proba = self.model.predict_proba(feature_matrix)[0]

        # Step 4: Get sentiment scores (same text VADER saw during training)
        sentiment = self.sentiment_extractor.extract(
            self.preprocessor.sentiment_text(text))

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

    # Split on row positions so the RAW text travels with the cleaned text
    # (needed to build the VADER view, which is derived from the raw tweet).
    all_positions = np.arange(len(df))
    train_pos, test_pos = train_test_split(
        all_positions,
        test_size=config["TEST_SIZE"],
        random_state=config["RANDOM_STATE"],
        stratify=df["label"],  # Maintain class proportions in both sets
    )

    df_train = df.iloc[train_pos]
    df_test = df.iloc[test_pos]

    X_train_text = df_train["cleaned_text"]
    X_test_text = df_test["cleaned_text"]
    y_train = df_train["label"]
    y_test = df_test["label"]
    raw_train_text = df_train["tweet_text"].tolist()
    raw_test_text = df_test["tweet_text"].tolist()

    print(f"  Train: {len(X_train_text)} samples")
    print(f"  Test:  {len(X_test_text)} samples")

    # ─── Phase 11.6: Build TF-IDF Vectorizer(s) ─────────────────────────
    print(f"\n[6/10] Building TF-IDF features...")
    tfidf_vectorizer = make_vectorizers(config)

    # ─── Phase 11.7: Build Hybrid Features ──────────────────────────────
    print(f"\n[7/10] Building hybrid features (TF-IDF + VADER)...")
    sentiment_extractor = SentimentExtractor()

    # VADER scores the lightly-normalized raw tweet rather than the
    # lemmatized lowercase text, so it keeps the caps/emoji/"!!!" signal it
    # is actually tuned on. Falls back to the cleaned text when disabled.
    if config.get("USE_SENTIMENT_TEXT", True):
        sent_train = [preprocessor.sentiment_text(t) for t in raw_train_text]
        sent_test = [preprocessor.sentiment_text(t) for t in raw_test_text]
    else:
        sent_train = sent_test = None

    # Fit TF-IDF on training data only, transform both train and test
    X_train, tfidf_vectorizer = build_hybrid_features(
        X_train_text.values,
        tfidf_vectorizer=tfidf_vectorizer,
        sentiment_extractor=sentiment_extractor,
        fit_tfidf=True,
        sentiment_texts=sent_train,
    )

    X_test, _ = build_hybrid_features(
        X_test_text.values,
        tfidf_vectorizer=tfidf_vectorizer,
        sentiment_extractor=sentiment_extractor,
        fit_tfidf=False,
        sentiment_texts=sent_test,
    )

# ─── Phase 11.8: Train Models ───────────────────────────────────────
    # Candidates are chosen by stratified K-fold CV on the TRAIN portion only.
    # The test split takes no part in model selection; it is scored once, at
    # the end, by whichever candidate won on cross-validation. A single inner
    # validation split would have been too small to separate these candidates:
    # they sit inside each other's noise band, so the standard error of a
    # ~5k-row split is wider than the differences being compared.
    print(f"\n[8/10] Training candidate models...")
    tr_rel, va_rel = train_test_split(
        np.arange(len(y_train)),
        test_size=config["VAL_SIZE"],
        random_state=config["RANDOM_STATE"],
        stratify=y_train,
    )
    # The inner split exists only to give XGBoost something to early-stop on.
    X_fit, y_fit = X_train[tr_rel], y_train.iloc[tr_rel]
    X_val, y_val = X_train[va_rel], y_train.iloc[va_rel]
    print(f"  Inner split (XGBoost early stopping only): fit={len(y_fit)}, "
          f"val={len(y_val)} (from train only)")

    candidate_factories = {}

    # Baseline: Extra Trees
    candidate_factories["Extra Trees"] = lambda: train_extra_trees(X_train, y_train, config)

    # Improved: XGBoost. Measured at the production feature width
    # (36.8k x 121k sparse) a single 300-tree depth-8 fit costs >17 min versus
    # 70s for the logistic regression, and it scores below the linear models,
    # so it is opt-in: set ENABLE_XGBOOST_CANDIDATE=True to re-measure.
    if use_xgboost and config.get("ENABLE_XGBOOST_CANDIDATE", False):
        candidate_factories["XGBoost"] = lambda: train_xgboost(
            X_fit, y_fit, X_val, y_val, config)

    # Linear candidates: on sparse TF-IDF these match or beat tree ensembles.
    candidate_factories["LinearSVC"] = lambda: train_linear_svc(X_train, y_train, config)
    candidate_factories["Logistic Regression"] = lambda: train_logistic_regression(
        X_train, y_train, config)

    # Hybrid ensemble over the validated members (weights from out-of-fold CV
    # in optimize_model.py, never from the test split).
    if config.get("ENABLE_ENSEMBLE", False) and config.get("ENSEMBLE_WEIGHTS"):
        members = [name for name in config["ENSEMBLE_MEMBERS"] if name in candidate_factories]
        shares = [config["ENSEMBLE_WEIGHTS"][config["ENSEMBLE_MEMBERS"].index(n)]
                  for n in members]
        if len(members) > 1:
            candidate_factories["Soft Voting Ensemble"] = lambda: train_ensemble(
                [candidate_factories[n]() for n in members], shares,
                X_train, y_train, config)

    # ─── Phase 11.9: Select the winner by cross-validation ───────────────
    print(f"\n[9/10] Cross-validating candidates on the train split "
          f"({config['CV_FOLDS']} folds)...")
    cv_scores = cross_validate_candidates(candidate_factories, X_train,
                                          y_train, config)

    best_name = select_best_candidate(cv_scores)
    print(f"  Selected: {best_name} "
          f"(rule: weighted F1, then macro F1 within 0.002, then log loss)")

    best_model = candidate_factories[best_name]()

    # ─── Phase 11.10: Evaluate on the held-out test split ────────────────
    # Only the selected model is scored on test, so the reported numbers are
    # an unbiased estimate rather than the maximum over several models.
    best_metrics = evaluate_model(best_model, X_test, y_test, label_encoder,
                                  model_name=best_name)

    # ─── Phase 11.11: Export ────────────────────────────────────────────
    print(f"\n[10/10] Exporting artifacts...")

    best_metrics["n_samples"] = len(df)
    metadata = export_artifacts(best_model, tfidf_vectorizer, label_encoder,
                               best_metrics, config)
    metadata["selection"] = {
        "selected_on": (f"{config['CV_FOLDS']}-fold stratified cross-validation "
                        "on the train split (test split never used)"),
        "cross_validation_scores": cv_scores,
        "rule": ("weighted F1; macro F1 inside a 0.002 noise band; "
                 "log loss as final tie-break"),
    }
    metadata_path = os.path.join(config["MODEL_DIR"], config["METADATA_FILE"])
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)

    # ─── Phase 11.12: Summary ───────────────────────────────────────────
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
        "cross_validation_scores": cv_scores,
        "test_metrics": best_metrics,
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
