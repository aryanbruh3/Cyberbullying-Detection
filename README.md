# 🛡️ Cyberbullying Detection System

Multi-class cyberbullying detection using a **hybrid Sentiment Analysis + Machine Learning** approach. Built for a final-year Computer Science project following a structured 17-phase ML workflow and IEEE research methodology.

## System Architecture

```
                       ┌─────────────────────────────────────────────┐
                       │         Text Preprocessing Pipeline         │
                       │  lowercase → URL/@/hashtag removal →       │
                       │  regex-clean → lemmatization (POS tagged)  │
                       └────────────────────┬────────────────────────┘
                                            │
                 ┌──────────────────────────┴──────────────────────────┐
                 │                   Hybrid Features                    │
                 │  ┌──────────────────┐      ┌─────────────────────┐  │
                 │  │  TF-IDF          │      │  VADER Sentiment    │  │
                 │  │  10k unigrams +   │  +   │  compound, pos,     │  │
                 │  │  bigrams          │      │  neg, neutral       │  │
                 │  └──────────────────┘      └─────────────────────┘  │
                 └──────────────────────────┬──────────────────────────┘
                                            │
                 ┌──────────────────────────▼──────────────────────────┐
                 │             Ensemble Classifier                      │
                 │   Extra Trees (baseline) OR XGBoost (improved)      │
                 └──────────────────────────┬──────────────────────────┘
                                            │
                    ┌───────────────┬────────┴────────┬───────────────┐
                    ▼               ▼                 ▼               ▼
             Training          Moderation        Flask API       Chrome Ext
             artifacts         Agent            + Web UI        + Clipboard
```

## Project Structure

```
ml project/
├── train_cyberbullying_model.py   # Main training pipeline
├── compare_models.py              # Baseline vs improved comparison → log
├── moderation_agent.py            # ALLOW/WARN/BLOCK/BAN rule engine
├── serve_agent.py                 # Local Flask REST API (post /analyze)
├── app.py                         # Flask web interface (post /predict)
├── index.html                     # Single-page polished UI
├── clipboard_monitor.py           # Passive clipboard watcher + notifications
├── requirements.txt
├── extension/                     # Chrome Manifest V3 extension
│   ├── manifest.json
│   ├── content.js                 # Auto-scan visible page text
│   ├── background.js              # Context menu + notifications
│   ├── popup.html / popup.js      # On/off toggle + manual check
│   └── icons/
├── cyberbullying_tweets.csv       # Dataset (download from Kaggle)
└── artifacts/                     # Generated model artifacts
    ├── cyberbullying_model.pkl
    ├── tfidf_vectorizer.pkl
    ├── label_encoder.pkl
    └── metadata.json
```

---

## 1. Install Dependencies

```bash
# Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

# Install Python packages
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('vader_lexicon'); nltk.download('averaged_perceptron_tagger')"
```

> **Note:** For the `clipboard_monitor.py` desktop notifications you need `pyperclip` and `winotify` (in requirements.txt). notifications only work on Windows.

## 2. Get the Dataset

1. Download **cyberbullying_tweets.csv** from Kaggle:
   https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification
2. Place the file in the project root folder.
3. It contains ~47,000 labeled tweets with columns `tweet_text` and `cyberbullying_type` (6 classes: `age`, `ethnicity`, `gender`, `religion`, `other_cyberbullying`, `not_cyberbullying`).

## 3. Train the Model

```bash
python train_cyberbullying_model.py
```

What it does:
- Loads & cleans the CSV (dedupe → regex-clean → lowercase → lemmatize)
- Builds hybrid features: TF-IDF (10k features, unigrams + bigrams) + 4 VADER scores
- 80/20 stratified split — TF-IDF fitted on **train only**
- Trains **Extra Trees** (class_weight="balanced") and **XGBoost** (sample_weight)
- Full evaluation: classification report + 6×6 confusion matrix PNG
- Exports artifacts to `artifacts/`
- Prints a live `predict_cyberbullying(text)` demo

| Model | Accuracy | Weighted F1 |
|-------|----------|-------------|
| Extra Trees (baseline) | ~83% | ~0.833 |
| XGBoost (improved)     | ~84% | ~0.840 |

Optional flags:

```bash
python train_cyberbullying_model.py --data path/to/file.csv
python train_cyberbullying_model.py --no-xgboost
python train_cyberbullying_model.py --predict "You are so stupid"
```

## 4. Compare Baseline vs Improved Model

```bash
python compare_models.py
```

Trains both models on the **same split**, compares accuracy / precision / recall / weighted & macro F1 / per-class F1, and writes the verdict to **`model_comparison.log`**.

Expected per-class F1 (reference):
- Best: `age`, `ethnicity`, `religion` → ~0.95
- Weakest: `other_cyberbullying`, `not_cyberbullying` → ~0.55–0.62

Known limit: occasional false positives on innocent text using strong sentiment words.

## 5. Run Each Interface

### a) Flask REST API (used by extension & clipboard monitor)

```bash
python serve_agent.py --port 5000
```

Test:

```bash
curl -X POST http://127.0.0.1:5000/analyze ^
     -H "Content-Type: application/json" ^
     -d "{\"text\": \"You are so stupid\", \"user_id\": \"u1\"}"
```

Response:

```json
{
  "action": "BLOCK",
  "class": "other_cyberbullying",
  "confidence": 0.91,
  "sentiment": {"compound": -0.6, "pos": 0.0, "neg": 0.6, "neu": 0.4},
  "all_probabilities": {...},
  "reasons": [...],
  "user_stats": {"warnings": 0, "blocks": 1, "bans": 0}
}
```

### b) Moderation Agent CLI

```bash
# Single live check
python moderation_agent.py --live "You are so stupid"
python moderation_agent.py --live "Your race makes you inferior" --user u42

# Bulk moderation from CSV (requires a "text" column)
python moderation_agent.py --csv messages.csv --output results.csv
```

Policy (configurable inside `POLICY`):
- `not_cyberbullying` → always **ALLOW**
- attack class, confidence < 0.75 → ALLOW
- confidence 0.75–0.87 → **WARN**
- confidence > 0.87 → **BLOCK**
- Last warning: 2 blocks from one user → **BAN**

### c) Flask Web Interface

```bash
python app.py --port 5050
```

Open **http://127.0.0.1:5050** — type or paste text, click an example pill, and view the colored class badge, confidence bar, all 6 class probabilities, and VADER sentiment breakdown.

### d) Chrome Extension (auto-scan pages)

1. Load the extension:
   - Open `chrome://extensions`
   - Enable **Developer mode** (top right)
   - Click **Load unpacked** and select the `extension/` folder
2. Ensure the local server is running: `python serve_agent.py`
3. The extension auto-scans visible page text in batches, rate-limited and deduplicated, and raises a **red-alert toast** on BLOCK/BAN detection.
4. Use the popup to toggle scanning on/off, or right-click selected text → **"Check selected text for cyberbullying"**.

### e) Clipboard Monitor (works in any app, no selection needed)

```bash
python clipboard_monitor.py
python clipboard_monitor.py --no-notify    # disable desktop toast
python clipboard_monitor.py --interval 2   # poll every 2 s
```

Polls the clipboard every 1s, classifies new copies automatically, and pops a **Windows desktop notification** (winotify) on strong cyberbullying detections.

---

## Preprocessing Consistency

Every module imports the shared `TextPreprocessor` / `SentimentExtractor` / `build_hybrid_features` from `train_cyberbullying_model.py`, so raw-text → features is **identical** across training, the API, the website, the extension, and the clipboard monitor.

## Important: XGBoost Version Sensitivity

Model artifacts are serialized with **joblib/pickle** and must be deserialized by the **same library versions** that produced them. XGBoost in particular changes its binary format across minor versions.

- Always retrain on the target deployment machine: `python train_cyberbullying_model.py`
- `metadata.json` records the exact library versions used.
- If you get a "model load failed" error, delete `artifacts/` and retrain.

---

## Writing the IEEE Report (Guide)

### Recommended report structure

1. **Introduction** — problem statement, social impact of cyberbullying, objectives.
2. **Related Work** — text classification, sentiment analysis, prior cyberbullying detection.
3. **Methodology** — the **hybrid architecture** (TF-IDF + VADER + ensemble ML).
4. **Proposed System** — system design diagram (see top of file), preprocessing detail, feature engineering, models, moderation policy.
5. **Experimental Setup** — Kaggle dataset (~47k tweets, 6 classes), 80/20 stratified split, hyperparameters table.
6. **Results & Discussion** — Extra Trees vs XGBoost comparison (use `model_comparison.log`), 6×6 confusion matrix (in `artifacts/`), per-class F1 analysis, error analysis incl. false-positive limitation.
7. **Moderation & Safety** — the ALLOW/WARN/BLOCK/BAN policy, repeat-offender tracking.
8. **Deployment Interfaces** — REST API, web UI, Chrome extension, clipboard monitor.
9. **Conclusion & Future Work** — limitations, transformer-based models (BERT/RoBERTa) as future direction.

### Tips to strengthen the report
- Cite that VADER is specifically tuned for social-media text.
- Motivate Extra Trees by its robustness on sparse high-dimensional features.
- Motivate XGBoost by its regularization + built-in class-weight handling.
- Report both weighted and macro F1 to acknowledge class-imbalance behavior.
- Include a false-positive example where innocent text with strong sentiment triggers WARN.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `XGBoostError: If no explicit 'booster'...` | Retrain on this machine (`python train_cyberbullying_model.py`) |
| `LookupError` on NLTK data | Re-run the NLTK download command from step 1 |
| Extension alerts but server is down | Start `python serve_agent.py`; extension degrades silently |
| `winotify` import fails | Older Windows builds need a different notifier; run with `--no-notify` |
| Command not recognized on Windows | Use `python`, not `python3`; PowerShell uses `^` not `\` for line continuation |