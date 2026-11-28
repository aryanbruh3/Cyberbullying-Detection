#!/usr/bin/env python3
# =============================================================================
# serve_agent.py
# =============================================================================
# DESCRIPTION:
#   Local Flask REST API server for the Cyberbullying Detection System.
#   Exposes a single POST /analyze endpoint that returns:
#       - class: predicted cyberbullying category
#       - confidence: model confidence score
#       - sentiment: VADER sentiment scores
#       - action: moderation decision (ALLOW / WARN / BLOCK / BAN)
#
#   Loads all model artifacts ONCE at startup (not per-request) for
#   maximum performance and consistency.
#
# USAGE:
#   python serve_agent.py
#   python serve_agent.py --port 5000 --artifacts ./artifacts
#
#   curl -X POST http://127.0.0.1:5000/analyze \
#        -H "Content-Type: application/json" \
#        -d '{"text": "You are so stupid"}'
#
# AUTHOR: Final-Year CS Project
# DATE: 2026
# =============================================================================

import os
import sys
import json
import argparse
from datetime import datetime

from flask import Flask, request, jsonify
from flask_cors import CORS

# Import shared components
from train_cyberbullying_model import CONFIG, CyberbullyingDetector
from moderation_agent import ModerationAgent

# =============================================================================
# CONFIGURATION
# =============================================================================
DEFAULT_HOST = "127.0.0.1"   # Bind to localhost only for security
DEFAULT_PORT = 5000

app = Flask(__name__)
CORS(app)  # Enable CORS for the Chrome extension

# Global agent instance (loaded once at startup)
_agent = None


# =============================================================================
# HEALTH CHECK ENDPOINT
# =============================================================================
@app.route("/health", methods=["GET"])
def health_check():
    """
    Health check endpoint for monitoring and the Chrome extension startup.

    Returns:
        JSON with service status and model metadata.
    """
    return jsonify({
        "status": "ok",
        "model": type(_agent.detector.model).__name__,
        "classes": list(_agent.detector.label_encoder.classes_),
        "time": datetime.now().isoformat(),
    })


# =============================================================================
# MAIN ANALYZE ENDPOINT
# =============================================================================
@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Classify a text and apply moderation rules.

    Request body (JSON):
        {
            "text": "string to analyze",      // required
            "user_id": "user identifier"      // optional, defaults to anonymous
        }

    Response body (JSON):
        {
            "class": "ethnicity",
            "confidence": 0.87,
            "sentiment": {"compound": -0.85, "pos": 0.0, "neg": 0.6, "neu": 0.4},
            "action": "BLOCK",
            "reasons": [...],
            "user_stats": {...},
            "all_probabilities": {...}
        }

    Error responses:
        400: Missing or empty 'text' field
        415: Not JSON content
        500: Internal server error
    """
    if _agent is None:
        return jsonify({"error": "Server not initialized"}), 500

    # ── Parse request ─────────────────────────────────────────────────
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 415

    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Missing required field: 'text'"}), 400

    text = data["text"]
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "'text' must be a non-empty string"}), 400

    user_id = data.get("user_id", "anonymous")

    # ── Moderate ──────────────────────────────────────────────────────
    try:
        result = _agent.moderate(text, user_id=user_id)
        # Include the raw text for client-side display
        result["text"] = text
        return jsonify(result), 200
    except Exception as exc:
        print(f"[ERROR] Analysis failed: {exc}")
        return jsonify({"error": "Internal analysis error"}), 500


# =============================================================================
# BATCH ENDPOINT (optional convenience)
# =============================================================================
@app.route("/analyze_batch", methods=["POST"])
def analyze_batch():
    """
    Classify multiple texts in a single request.

    Request body (JSON):
        {"texts": ["text1", "text2", ...]}

    Returns:
        {"results": [<result>, <result>, ...]}
    """
    if _agent is None:
        return jsonify({"error": "Server not initialized"}), 500

    data = request.get_json(silent=True)
    if not data or "texts" not in data or not isinstance(data["texts"], list):
        return jsonify({"error": "Missing required field: 'texts' (list)"}), 400

    results = []
    for text in data["texts"][:200]:  # Limit batch size to 200
        if not isinstance(text, str) or not text.strip():
            continue
        result = _agent.moderate(text, user_id="anonymous")
        result["text"] = text
        results.append(result)

    return jsonify({"results": results}), 200


# =============================================================================
# INITIALIZATION
# =============================================================================
def init_agent(artifact_dir=None):
    """
    Load all model artifacts once at startup.

    Args:
        artifact_dir (str): Path to model artifacts directory.
    """
    global _agent
    print("Loading moderation agent...")
    start = datetime.now()
    _agent = ModerationAgent(artifact_dir=artifact_dir)
    elapsed = (datetime.now() - start).total_seconds()
    print(f"Agent ready in {elapsed:.1f}s")


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Cyberbullying Detection - Local Flask API Server"
    )
    parser.add_argument(
        "--host", type=str, default=DEFAULT_HOST,
        help=f"Host to bind (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT,
        help=f"Port to bind (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--artifacts", type=str, default=None,
        help="Directory containing trained model artifacts",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable Flask debug mode",
    )
    args = parser.parse_args()

    # Initialize model artifacts
    init_agent(args.artifacts)

    # Run the server
    print(f"\nServer running at http://{args.host}:{args.port}")
    print("Endpoints:")
    print("  POST /analyze       - Analyze a single text")
    print("  POST /analyze_batch - Analyze multiple texts")
    print("  GET  /health        - Health check")
    print("\nPress Ctrl+C to stop.\n")

    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()