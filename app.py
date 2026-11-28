#!/usr/bin/env python3
# =============================================================================
# app.py
# =============================================================================
# DESCRIPTION:
#   Flask website for the Cyberbullying Detection System.
#   Serves a single-page UI (index.html) and exposes a /predict API endpoint
#   for real-time text classification with visualization.
#
#   Features:
#       - Single-page UI with polished modern design
#       - Color-coded class badge on prediction
#       - Confidence bar visualization
#       - All 6 class probability breakdown
#       - Sentiment analysis display
#       - Pre-filled example buttons for quick testing
#
# USAGE:
#   python app.py
#   python app.py --port 5050
#   python app.py --host 0.0.0.0 --port 8080
#
#   Open http://127.0.0.1:5050 in your browser
#
# AUTHOR: Final-Year CS Project
# DATE: 2026
# =============================================================================

import os
import sys
import argparse

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# Import shared components
from train_cyberbullying_model import CONFIG, CyberbullyingDetector
from moderation_agent import decide_action

# =============================================================================
# APP INITIALIZATION
# =============================================================================
app = Flask(
    __name__,
    template_folder=".",  # Serve index.html from project root
)
CORS(app)

# Global detector (loaded once at startup for max performance)
_detector = None


# =============================================================================
# ROUTES
# =============================================================================
@app.route("/", methods=["GET"])
def index():
    """
    Serve the main single-page UI.

    Returns:
        HTML: The index.html template with example text data for the
        JavaScript frontend to populate.
    """
    examples = [
        "I hate you, you are so ugly",
        "People from that country are all criminals",
        "Women should stay in the kitchen",
        "Old people are useless and annoying",
        "God doesn't exist, religion is a scam",
        "Have a great day everyone! Stay positive!",
        "Kys you worthless trash",
        "Your race is inferior",
    ]
    return render_template("index.html", examples=examples)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Classify text for cyberbullying.

    Request body (JSON):
        {"text": "string to classify"}

    Response body (JSON):
        {
            "class": "ethnicity",
            "confidence": 0.87,
            "all_probabilities": {"age": 0.02, "ethnicity": 0.87, ...},
            "sentiment": {"compound": -0.85, "pos": 0.0, ...},
            "action": "BLOCK",
            "text": "your input text"
        }

    Errors:
        400: Invalid or empty input
        500: Server internal error
    """
    if _detector is None:
        return jsonify({"error": "Model not loaded"}), 500

    # Parse and validate input
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400

    text = data["text"]
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Text cannot be empty"}), 400

    # Run inference
    try:
        result = _detector.predict(text)

        # Delegate to the shared moderation policy (moderation_agent.decide_action)
        # so this UI can never drift from the CLI/API thresholds.
        result["action"] = decide_action(
            result["class"],
            result.get("toxicity", result["confidence"]),
        )
        return jsonify(result), 200

    except Exception as exc:
        print(f"[ERROR] Prediction failed: {exc}")
        return jsonify({"error": str(exc)}), 500


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "model": type(_detector.model).__name__ if _detector else "none",
    })


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Cyberbullying Detection - Flask Web Interface"
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--artifacts", type=str, default=None)
    args = parser.parse_args()

    # Load model once at startup
    global _detector
    print("Loading cyberbullying detection model...")
    _detector = CyberbullyingDetector(artifact_dir=args.artifacts)
    print("Model loaded successfully.\n")

    print(f"Web interface running at: http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.\n")

    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()