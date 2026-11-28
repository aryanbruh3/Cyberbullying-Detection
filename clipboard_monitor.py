#!/usr/bin/env python3
# =============================================================================
# clipboard_monitor.py
# =============================================================================
# DESCRIPTION:
#   Background desktop program that continuously monitors the system clipboard.
#   Whenever new text is copied (in ANY application), it is automatically
#   classified for cyberbullying. On a BLOCK/BAN verdict, a Windows desktop
#   notification is raised.
#
#   Works passively with zero selection required — relies solely on the
#   clipboard. Uses pyperclip for clipboard access and winotify for
#   Windows desktop toast notifications.
#
# USAGE:
#   python clipboard_monitor.py                # Default: CLI logging only
#   python clipboard_monitor.py --no-notify    # Disable desktop notifications
#   python clipboard_monitor.py --interval 2   # Poll every 2 seconds
#
# AUTHOR: Final-Year CS Project
# DATE: 2026
# =============================================================================

import os
import sys
import time
import argparse
import threading
from datetime import datetime
from collections import deque

# Allow emoji/Unicode output on Windows consoles defaulting to cp1252
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

# ── Clipboard access ────────────────────────────────────────────────────────
try:
    import pyperclip
except ImportError:
    print("[ERROR] pip install pyperclip")
    sys.exit(1)

# ── Windows notification (desktop toast) ───────────────────────────────────
_notify_available = False
try:
    from winotify import Notification, audio as winotify_audio
    _notify_available = True
except ImportError:
    # Graceful degradation: app still runs with console output only
    print("  [INFO] winotify not installed. Install with: pip install winotify")

# Import shared components
from train_cyberbullying_model import CONFIG, CyberbullyingDetector
from moderation_agent import decide_action, POLICY

# =============================================================================
# CONFIGURATION
# =============================================================================
DEFAULT_POLL_INTERVAL = 1.0   # Seconds between clipboard checks
MIN_TEXT_LENGTH = 4           # Ignore clipboard content shorter than this
HISTORY_SIZE = 50             # Keep last N watched values for dedup
COOLDOWN_NOTIFY_S = 8         # Min seconds between desktop notifications


class ClipboardMonitor:
    """
    Passive clipboard watcher.

    Polls the system clipboard on an interval. When the clipboard content
    CHANGES, the new text is classified. Strong cyberbullying verdicts
    trigger an optional Windows desktop toast notification.

    Features:
        - Deduplication via a rolling history deque (clipboard changes only)
        - Rate-limited notifications to prevent alert-spam
        - Configurable notification on/off
        - Console color-coded logging
    """

    def __init__(self, poll_interval=DEFAULT_POLL_INTERVAL,
                 enable_notify=True, artifact_dir=None):
        """
        Args:
            poll_interval (float): Seconds between clipboard polls.
            enable_notify (bool): Whether to show desktop notifications.
            artifact_dir (str): Directory containing model artifacts.
        """
        self.poll_interval = poll_interval
        self.enable_notify = enable_notify and _notify_available

        # Load ML model artifacts
        print("Loading cyberbullying detector...")
        self.detector = CyberbullyingDetector(artifact_dir=artifact_dir)

        # Clipboard state tracking
        self._last_value = None
        self._history = deque(maxlen=HISTORY_SIZE)
        self._last_notify_time = 0.0

        # Runtime stats
        self.stats = {
            "polls": 0,
            "new_copies": 0,
            "toxic_detected": 0,
            "last_check": None,
        }

        print(f"Clipboard monitor initialized: "
              f"interval={poll_interval}s, notify={self.enable_notify}")

    # ── Main loop ──────────────────────────────────────────────────────
    def run(self):
        """Start the infinite monitoring loop."""
        print("Monitoring clipboard. Press Ctrl+C to stop.")
        print("-" * 60)

        try:
            while True:
                self._poll_once()
                time.sleep(self.poll_interval)
        except KeyboardInterrupt:
            print("\nStopped by user.")
            self._print_stats()

    def _poll_once(self):
        """Single clipboard poll iteration."""
        self.stats["polls"] += 1
        self.stats["last_check"] = datetime.now().isoformat()

        try:
            current = pyperclip.paste()
        except Exception as exc:
            print(f"[WARN] Clipboard read failed: {exc}")
            return

        # Skip if content unchanged or too short
        is_new = current != self._last_value
        too_short = len(current.strip()) < MIN_TEXT_LENGTH

        self._last_value = current
        if not is_new or too_short:
            return

        # Skip if we've already analyzed this exact text
        if current in self._history:
            return
        self._history.append(current)

        self.stats["new_copies"] += 1
        self._analyze(current)

    # ── Analysis and verdict handling ──────────────────────────────────
    def _analyze(self, text):
        """Classify the new clipboard text and act on the verdict."""
        try:
            result = self.detector.predict(text)
            self._handle_verdict(result)
        except Exception as exc:
            print(f"[ERROR] Classification failed: {exc}")

    def _handle_verdict(self, result):
        """
        Print verdict with color coding and optionally raise a toast.

        Colors:
            Green   = all good
            Yellow  = warning
            Red     = harmful
        """
        cls = result["class"]
        conf = result["confidence"]
        compound = result["sentiment"]["compound"]

        # Use the shared policy for the toxic/borderline split so the
        # clipboard monitor agrees with the CLI and the REST API.
        action = decide_action(cls, result.get("toxicity", conf), POLICY)
        is_toxic = action in ("BLOCK", "BAN")
        is_borderline = action == "WARN"

        ts = datetime.now().strftime("%H:%M:%S")

        if is_toxic:
            color = "\033[91m"   # Red
            emoji = "🚨"
            self.stats["toxic_detected"] += 1
            self._maybe_notify(result)
        elif is_borderline:
            color = "\033[93m"   # Yellow
            emoji = "⚠️"
        else:
            color = "\033[92m"   # Green
            emoji = "✅"

        reset = "\033[0m"
        raw_text = result.get("text", result.get("cleaned_text", ""))
        snippet = raw_text[:70].replace("\n", " ")
        print(f"{ts} {emoji} [{cls}] conf={conf:.2f} "
              f"sent={compound:+.2f} | {snippet}")

        # Toggle color off in log line
        if is_borderline or is_toxic:
            print(f"             {color}{result['class']}{reset} detected. "
                  f"Action: {'BLOCK/BAN' if is_toxic else 'Monitor'}")

    # ── Desktop notification (rate-limited) ────────────────────────────
    def _maybe_notify(self, result):
        """
        Show a Windows toast for serious verdicts.

        Rate-limited to COOLDOWN_NOTIFY_S to avoid notification spam when
        a user rapidly copies several toxic texts.
        """
        now = time.time()
        if now - self._last_notify_time < COOLDOWN_NOTIFY_S:
            return
        self._last_notify_time = now

        if not self.enable_notify:
            return

        try:
            toast = Notification(
                app_id="Cyberbullying Shield",
                title="🚨 Possible cyberbullying detected",
                msg=(
                    f"Type: {result['class']}\n"
                    f"Confidence: {result['confidence']:.0%}\n"
                    f"Text: {result['text'][:60]}"
                ),
                icon=r"C:\Windows\System32\shell32.dll",
                duration="short",
            )
            toast.set_audio(winotify_audio.Mail, loop=False)
            toast.show()
        except Exception as exc:
            print(f"[WARN] Toast notification failed: {exc}")

    # ── Stats reporting ────────────────────────────────────────────────
    def _print_stats(self):
        """Print monitoring session statistics."""
        print("-" * 60)
        print("Clipboard monitor session summary:")
        print(f"  Polls:              {self.stats['polls']}")
        print(f"  New copies seen:    {self.stats['new_copies']}")
        print(f"  Toxic detections:   {self.stats['toxic_detected']}")
        print("-" * 60)


# =============================================================================
# CLI ENTRY POINT
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Passive clipboard monitor with cyberbullying detection"
    )
    parser.add_argument(
        "--interval", type=float, default=DEFAULT_POLL_INTERVAL,
        help=f"Poll interval in seconds (default: {DEFAULT_POLL_INTERVAL})",
    )
    parser.add_argument(
        "--no-notify", action="store_true",
        help="Disable Windows desktop toast notifications",
    )
    parser.add_argument(
        "--artifacts", type=str, default=None,
        help="Directory containing trained model artifacts",
    )
    args = parser.parse_args()

    monitor = ClipboardMonitor(
        poll_interval=args.interval,
        enable_notify=not args.no_notify,
        artifact_dir=args.artifacts,
    )
    monitor.run()


if __name__ == "__main__":
    main()