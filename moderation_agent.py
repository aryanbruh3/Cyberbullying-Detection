#!/usr/bin/env python3
# =============================================================================
# moderation_agent.py
# =============================================================================
# DESCRIPTION:
#   Rule-based moderation agent that applies moderation ACTIONS on top of
#   the ML model predictions. Decides ALLOW / WARN / BLOCK / BAN based on:
#       - Attack class (age, ethnicity, gender, religion, other)
#       - Prediction confidence
#       - Repeat-offender history (per-user tracking)
#
# MODERATION POLICY:
#   ┌─────────────────────┬────────────┬────────────┬────────────┐
#   │ Confidence          │ <0.75      │ 0.75-0.87  │ >0.87      │
#   ├─────────────────────┼────────────┼────────────┼────────────┤
#   │ not_cyberbullying   │ ALLOW      │ ALLOW      │ ALLOW      │
#   │ age/ethnicity/      │ ALLOW      │ WARN       │ BLOCK      │
#   │ gender/religion     │            │            │            │
#   │ other_cyberbullying │ ALLOW      │ WARN       │ BLOCK      │
#   └─────────────────────┴────────────┴────────────┴────────────┘
#   BAN: 3+ BLOCK actions from the same user within the session.
#
# The confidence thresholds are adjustable via POLICY DICT below.
#
# USAGE:
#   python moderation_agent.py --live "text"          # Single live check
#   python moderation_agent.py --csv input.csv        # Bulk CSV moderation
#
# AUTHOR: Final-Year CS Project
# DATE: 2026
# =============================================================================

import os
import sys
import csv
import json
import re
import argparse
from datetime import datetime
from collections import defaultdict

import pandas as pd

# Allow Unicode/ANSI output on Windows consoles defaulting to cp1252
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

# Import the shared inference class from the training pipeline
from train_cyberbullying_model import (
    CONFIG,
    CyberbullyingDetector,
    TextPreprocessor,
)

# =============================================================================
# MODERATION POLICY
# =============================================================================
# Centralized policy configuration. Tune these thresholds to adjust the
# strictness of the moderation agent.
POLICY = {
    # Confidence thresholds for attack classes (negative classes)
    "warn_threshold": 0.75,    # Confidence >= this triggers WARN
    "block_threshold": 0.87,   # Confidence >= this triggers BLOCK
    "ban_threshold": 0.95,     # Confidence >= this triggers BAN directly

    # Sentinel classes that are NEVER moderated (even at high confidence)
    "safe_classes": {"not_cyberbullying"},

    # Repeat-offender policy
    "max_blocks_before_ban": 2,  # A user gets BANNED after 2 blocks

    # Hard-blocked toxic keywords (safety net beyond ML confidence)
    # These act as an absolute rule regardless of model prediction.
    "hard_tags": {
        "age": 0.95,
        "ethnicity": 0.95,
        "gender": 0.95,
        "religion": 0.95,
        "other_cyberbullying": 0.90,
    },

    # Severity weights per class (used for user violation scoring)
    "class_weights": {
        "age": 1.0,
        "ethnicity": 1.5,
        "gender": 1.5,
        "religion": 1.5,
        "other_cyberbullying": 1.0,
        "not_cyberbullying": 0.0,
    },
}

# Toxicity keyword lexicon for hard-tag fallback (safety net)
#
# These are matched with word boundaries (see _hard_keyword_check), so they
# must be standalone words. Terms that collide with innocent usage have been
# dropped: "old" matched "bold"/"hold"/"sold"/"good old", "kid" matched
# "kidnapping". Keeping them caused 2.8% false positives on held-out benign
# text while adding almost no toxic recall.
#
# Measured on the held-out split, this net is a weak signal by design: it
# catches ~15% of toxic text at ~2% benign FP. It is a floor for obvious
# abuse, not a substitute for the model.
TOXIC_KEYWORDS = {
    "age": ["boomer", "wrinkles", "senile", "immature"],
    "ethnicity": ["cracker", "spic", "chink", "go back to your country"],
    "gender": ["slut", "whore", "simp", "incel", "mgtow", "femoid"],
    "religion": ["infidel", "heathen", "kafir", "heretic", "god hater"],
    "other_cyberbullying": ["kys", "kill yourself", "delete yourself",
                            "worthless", "loser", "uninstall", "moron",
                            "idiots", "stupid idiot"],
}

# Pre-compiled word-boundary matchers, built once at import.
_TOXIC_PATTERNS = {
    tag: [(kw, re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE))
          for kw in kws]
    for tag, kws in TOXIC_KEYWORDS.items()
}


def decide_action(cls, toxicity, policy=None, user_blocks=0):
    """
    Map a classification onto an ALLOW / WARN / BLOCK / BAN action.

    THIS IS THE SINGLE SOURCE OF TRUTH for moderation thresholds.
    app.py, serve_agent.py and clipboard_monitor.py must all call this
    rather than re-implementing the cutoffs, otherwise they drift.

    Uses `toxicity` (1 - P(not_cyberbullying)), NOT `confidence`
    (max class probability). The distinction matters: max class probability
    is badly behaved on short text. "You are so stupid" scores 0.66 as a max
    probability because the five attack classes split the mass between them,
    but 0.76 as toxicity, so it moderates instead of being waved through.
    On the held-out split, toxicity separates toxic from benign at
    ROC-AUC 0.96 vs 0.85 for max class probability.

    Args:
        cls (str): Predicted class label.
        toxicity (float): 1 - P(not_cyberbullying), in [0, 1].
        policy (dict): Policy dict; defaults to POLICY.
        user_blocks (int): Prior block count, for repeat-offender escalation.

    Returns:
        str: One of "ALLOW", "WARN", "BLOCK", "BAN".
    """
    p = policy or POLICY

    if cls in p["safe_classes"]:
        return "ALLOW"

    if toxicity >= p["ban_threshold"]:
        return "BAN"
    if toxicity >= p["block_threshold"]:
        if user_blocks >= p["max_blocks_before_ban"]:
            return "BAN"
        return "BLOCK"
    if toxicity >= p["warn_threshold"]:
        return "WARN"
    return "ALLOW"


class ModerationAgent:
    """
    Moderation agent that combines ML predictions with rule-based policies.

    Responsibilities:
        - Classify text via the hybrid TF-IDF + VADER model
        - Apply confidence-based action rules
        - Track repeat offenders per user/session
        - Provide single-text and batch (CSV) moderation

    Actions:
        ALLOW  - Content is safe, no intervention
        WARN   - Content is borderline, user receives a warning
        BLOCK  - Content is clearly toxic, content removed, user flagged
        BAN    - User has repeated violations, account suspended
    """

    def __init__(self, artifact_dir=None, policy=None):
        """
        Initialize the agent and load model artifacts.

        Args:
            artifact_dir (str): Path to trained artifacts.
            policy (dict): Override the default moderation policy.
        """
        if artifact_dir is None:
            artifact_dir = CONFIG["MODEL_DIR"]

        # Load the ML detector (reuses preprocessed pipeline)
        self.detector = CyberbullyingDetector(artifact_dir=artifact_dir)
        self.preprocessor = TextPreprocessor()

        # Merge policy (default + overrides)
        self.policy = dict(POLICY)
        if policy:
            self.policy.update(policy)

        # Per-user violation tracking state
        self.user_blocks = defaultdict(int)    # user_id -> block count
        self.user_warnings = defaultdict(int)  # user_id -> warning count
        self.moderated_sessions = 0

    # ── Helper: hard keyword check ─────────────────────────────────────
    def _hard_keyword_check(self, text):
        """
        Safety-net keyword scan.

        Returns (tag, score) if a toxic keyword pattern is detected.

        IMPORTANT: This is a FALLBACK safety measure. The primary signal
        is the model. Keywords alone never trigger an action above WARN
        unless the model agrees.

        Matching is word-boundary based, not substring: "kid" must not fire
        on "kidnapping" and "old" must not fire on "bold"/"hold"/"sold".
        """
        for tag, patterns in _TOXIC_PATTERNS.items():
            for _kw, rx in patterns:
                if rx.search(text):
                    return tag, self.policy["hard_tags"].get(tag, 0.90)
        return None, 0.0

    # ── Core moderation decision ───────────────────────────────────────
    def moderate(self, text, user_id="anonymous", session_id=None):
        """
        Analyze text and return a moderation decision.

        The decision is a combination of:
            1. ML model class + confidence
            2. Toxicity keyword safety-net
            3. User's violation history

        Args:
            text (str): Text to moderate.
            user_id (str): Identifier for the message sender.
            session_id (str): Optional session identifier.

        Returns:
            dict: Moderation result containing action, class, confidence,
                  sentiment, and user stats.
        """
        # ── Step 1: Classify via ML model ──────────────────────────────
        result = self.detector.predict(text)
        cls = result["class"]
        confidence = result["confidence"]
        # Toxicity aggregates all attack classes; see decide_action().
        toxicity = result.get("toxicity", confidence)

        # ── Step 2: Hard keyword safety check ──────────────────────────
        hard_tag, hard_score = self._hard_keyword_check(text)

        # ── Step 3: Determine action ───────────────────────────────────
        action = "ALLOW"
        reasons = []

        if cls in self.policy["safe_classes"]:
            # Model says benign. Honour that, but let the keyword safety net
            # escalate to WARN so blatant abuse is never waved through
            # (e.g. "kill yourself nobody loves you trash" is classified
            # not_cyberbullying by the model but is obviously not safe).
            if hard_tag is not None:
                action = "WARN"
                reasons.append(f"Toxic keyword pattern detected: '{hard_tag}'")
        else:
            # Text predicted as cyberbullying - delegate to shared policy
            action = decide_action(
                cls, toxicity, self.policy, self.user_blocks[user_id]
            )
            if action == "BAN":
                if toxicity >= self.policy["ban_threshold"]:
                    reasons.append(
                        f"High-confidence {cls} attack ({toxicity:.2f})"
                    )
                else:
                    reasons.append(
                        f"Repeat offender (block #{self.user_blocks[user_id] + 1})"
                    )
            elif action == "BLOCK":
                reasons.append(f"{cls} attack detected at {toxicity:.2f} toxicity")
            elif action == "WARN":
                if hard_tag is not None:
                    reasons.append(
                        f"{cls} attack ({toxicity:.2f} toxicity); "
                        f"keyword pattern '{hard_tag}'"
                    )
                else:
                    reasons.append(f"Possible {cls} attack ({toxicity:.2f} toxicity)")
            elif action == "ALLOW" and hard_tag is not None:
                # Model is unsure but a hard keyword is present: WARN floor.
                action = "WARN"
                reasons.append(
                    f"Low model toxicity ({toxicity:.2f}) but keyword "
                    f"pattern '{hard_tag}' present"
                )

        # ── Step 4: Update user violation state ────────────────────────
        self._update_user_state(user_id, action)

        # ── Step 5: Build response ─────────────────────────────────────
        user_stats = {
            "warnings": self.user_warnings[user_id],
            "blocks": self.user_blocks[user_id],
            "bans": int(self.user_blocks[user_id] > self.policy["max_blocks_before_ban"]),
        }

        self.moderated_sessions += 1

        return {
            "action": action,
            "class": cls,
            "confidence": confidence,
            "toxicity": round(toxicity, 4),
            "sentiment": result["sentiment"],
            "all_probabilities": result["all_probabilities"],
            "reasons": reasons,
            "user_stats": user_stats,
            "timestamp": datetime.now().isoformat(),
        }

    # ── User state tracking ────────────────────────────────────────────
    def _update_user_state(self, user_id, action):
        """Update per-user violation counters based on action."""
        if action == "WARN":
            self.user_warnings[user_id] += 1
        elif action == "BLOCK":
            self.user_blocks[user_id] += 1
        elif action == "BAN":
            self.user_blocks[user_id] += 1

    def moderate_for_user(self, text, user_id, max_blocks_before_ban=None):
        """
        User-aware moderation with configurable ban threshold.

        Identical to moderate() but allows per-call override of ban rules.

        Args:
            text (str): Text to moderate.
            user_id (str): User identifier.
            max_blocks_before_ban (int): Override ban threshold for this call.

        Returns:
            dict: Moderation result.
        """
        if max_blocks_before_ban is not None:
            original = self.policy["max_blocks_before_ban"]
            self.policy["max_blocks_before_ban"] = max_blocks_before_ban
            result = self.moderate(text, user_id=user_id)
            self.policy["max_blocks_before_ban"] = original
            return result
        return self.moderate(text, user_id=user_id)

    # ── CSV batch moderation ───────────────────────────────────────────
    def moderate_csv(self, input_csv, output_csv=None):
        """
        Moderate an entire CSV file.

        Expected input columns:
            - text            (required)
            - user_id         (optional, defaults to 'anonymous')
            - message_id      (optional, carried through to output)

        Args:
            input_csv (str): Path to input CSV.
            output_csv (str): Path for output CSV. Defaults to
                             '<input>_moderated.csv'.

        Returns:
            pd.DataFrame: Moderation results.
        """
        if output_csv is None:
            output_csv = input_csv.replace(".csv", "_moderated.csv")

        df = pd.read_csv(input_csv, encoding="utf-8")
        if "text" not in df.columns:
            print(f"[ERROR] Input CSV must have a 'text' column. Found: {list(df.columns)}")
            return None

        if "user_id" not in df.columns:
            df["user_id"] = "anonymous"

        results = []
        print(f"Moderating {len(df)} messages...")
        for idx, row in df.iterrows():
            result = self.moderate(row["text"], user_id=row["user_id"])
            results.append({
                "message_id": row.get("message_id", idx),
                "user_id": row["user_id"],
                "text": row["text"],
                "action": result["action"],
                "class": result["class"],
                "confidence": result["confidence"],
                "reasons": "; ".join(result["reasons"]),
            })
            if idx % 100 == 0:
                print(f"  ... {idx}/{len(df)}")

        output_df = pd.DataFrame(results)
        output_df.to_csv(output_csv, index=False, encoding="utf-8")
        print(f"Done. Results saved to: {output_csv}")
        return output_df

    # ── State persistence ──────────────────────────────────────────────
    def save_state(self, path="moderation_state.json"):
        """Persist user violation state to disk."""
        state = {
            "user_blocks": dict(self.user_blocks),
            "user_warnings": dict(self.user_warnings),
            "sessions": self.moderated_sessions,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        print(f"State saved to {path}")

    def load_state(self, path="moderation_state.json"):
        """Restore user violation state from disk."""
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                state = json.load(f)
            self.user_blocks = defaultdict(int, state.get("user_blocks", {}))
            self.user_warnings = defaultdict(int, state.get("user_warnings", {}))
            self.moderated_sessions = state.get("sessions", 0)
            print(f"State loaded from {path}: {len(self.user_blocks)} tracked users")
            return True
        return False


# =============================================================================
# PRETTY CONSOLE RENDERING
# =============================================================================
def print_verdict(result, verbose=False):
    """
    Render a moderation result with color-coding on the console.

    Windows console supports ANSI escape codes in recent versions and
    with colorama installed; otherwise fall back to plain text.
    """
    action = result["action"]
    colors = {
        "ALLOW": "\033[92m",   # Green
        "WARN":  "\033[93m",   # Yellow
        "BLOCK": "\033[91m",   # Red
        "BAN":   "\033[91m",   # Red (bold)
    }
    reset = "\033[0m"

    color = colors.get(action, "")
    print(f"\n  Action: {color}{action}{reset}")
    print(f"  Class:  {result['class']}")
    print(f"  Conf:   {result['confidence']:.2%}")
    print(f"  Sent:   compound={result['sentiment']['compound']:+.2f}")

    if verbose and result["all_probabilities"]:
        print("  Probabilities:")
        for cls, prob in sorted(result["all_probabilities"].items(),
                                key=lambda x: -x[1]):
            bar = "#" * int(prob * 30)
            print(f"    {cls:25s}: {prob:.4f} {bar}")

    if result["reasons"]:
        print(f"  Why:    {'; '.join(result['reasons'])}")

    if result["user_stats"]["blocks"] > 0:
        us = result["user_stats"]
        print(f"  User:   warnings={us['warnings']}, "
              f"blocks={us['blocks']}, bans={us['bans']}")


# =============================================================================
# CLI INTERFACE
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Cyberbullying Moderation Agent - rule engine over ML predictions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python moderation_agent.py --live "You are so stupid"
  python moderation_agent.py --live "Your race makes you inferior" --user u42
  python moderation_agent.py --csv messages.csv
  python moderation_agent.py --csv messages.csv --output results.csv
        """,
    )
    parser.add_argument(
        "--live", type=str, default=None,
        help="Analyze a single text and print the moderation decision",
    )
    parser.add_argument(
        "--user", type=str, default="anonymous",
        help="User ID for the --live text (for repeat-offender tracking)",
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Moderate an entire CSV file (requires 'text' column)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for CSV moderation results",
    )
    parser.add_argument(
        "--artifacts", type=str, default=None,
        help="Directory containing trained model artifacts",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Show full class probabilities",
    )
    args = parser.parse_args()

    # Initialize agent
    agent = ModerationAgent(artifact_dir=args.artifacts)
    agent.load_state()

    if args.live:
        result = agent.moderate(args.live, user_id=args.user)
        print_verdict(result, verbose=args.verbose)
        agent.save_state()

    elif args.csv:
        agent.moderate_csv(args.csv, args.output)
        agent.save_state()

    else:
        parser.print_help()


if __name__ == "__main__":
    main()