# AGENTS.md

Cyberbullying detection system: TF-IDF + VADER sentiment → XGBoost/ExtraTrees, exposed
through 4 interfaces. Windows-only project, no CI, no git repo, no tests.

## Commands

```powershell
python -m venv .venv; .venv\Scripts\activate    # .venv does not currently exist
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ('wordnet','omw-1.4','vader_lexicon','averaged_perceptron_tagger')]"
```

The NLTK corpora download in the README omits `averaged_perceptron_tagger`, but
lemmatization needs it — without it you get a `LookupError` at first `clean_text` call.

```powershell
python train_cyberbullying_model.py             # full retrain, ~15-25 min
python train_cyberbullying_model.py --predict "You are so stupid"   # no retrain, instant
python compare_models.py                        # rewrites model_comparison.log
python serve_agent.py --port 5000               # REST API for extension + clipboard monitor
python app.py --port 5050                       # web UI, serves index.html
python moderation_agent.py --live "text" --user u1
python clipboard_monitor.py                     # Windows toast, needs clipboard monitor running
```

Two independent Flask servers, different ports and different routes: `serve_agent.py` = `/analyze`
(extension, clipboard monitor), `app.py` = `/predict` (web UI). Don't cross the wires.

## Preprocessing is a shared contract, not a per-module detail

Every module imports `TextPreprocessor`, `SentimentExtractor`, `build_hybrid_features`,
and `CyberbullyingDetector` from `train_cyberbullying_model.py`. Training and all 4 inference
paths must transform raw text identically or you get silent feature skew. When touching the
cleaning pipeline, retrain — a stale `artifacts/` against new preprocessing scores garbage.

Lemmatization is the bottleneck: ~85 samples/sec single-threaded, so `clean_batch` over the
47k-row dataset is **~11 minutes** of pure preprocessing before training even starts. Budget for
it, and don't run it casually just to test a change. `predict` on a single string is fast.

## Artifact version pinning is load-bearing

`artifacts/*.pkl` are pickle/joblib dumps. They only load on the exact library versions recorded
in `artifacts/metadata.json` — XGBoost especially breaks its binary format across minor versions.
Currently: sklearn 1.9.0, xgboost 3.4.0, numpy 2.3.4, Python 3.13.7. If you see a model-load
error, delete `artifacts/` and retrain rather than reinstalling to match.

Retraining overwrites `metadata.json`, both `*_report.txt` files, and both confusion-matrix PNGs.
`model_comparison.log` is only rewritten by `compare_models.py`, so it silently goes stale
relative to a fresh training run.

## Known live bug: fixed in v1.3.3 (was: confidence under-calibration, moderation never fired)

Fixed. `decision` now runs on `toxicity`; see the section below. Original symptom,
kept because it recurs if anyone reintroduces the old gate: `confidence` comes
straight from `np.max(predict_proba)`, and on short insults XGBoost's raw
probabilities are far too low.

| text | class | confidence | toxicity | action |
|---|---|---|---|---|
| `You are so stupid` | other_cyberbullying | 0.66 | 0.76 | WARN |
| `Your race makes you inferior` | other_cyberbullying | 0.46 | 0.57 | ALLOW |
| `Nobody likes you, kill yourself` | other_cyberbullying | 0.48 | 0.57 | WARN |
| `stupid idiot moron` | other_cyberbullying | 0.90 | 0.93 | BLOCK |

The README's sample response (`"action": "BLOCK", "confidence": 0.91`) was
aspirational, not real output. Any "the detector is broken" report is probably
this, not a load failure.

Also note `other_cyberbullying` and `not_cyberbullying` are genuinely the weak classes (~0.61-0.63
F1, see `model_comparison.log`); the dataset is class-balanced, so this is vocabulary overlap, not
imbalance, and `compute_sample_weight("balanced")` is a no-op here.

## Moderation decisions use `toxicity`, not `confidence`

`CyberbullyingDetector.predict()` returns BOTH:
- `confidence` = `np.max(predict_proba)` — max class probability. Under-confident
  and badly behaved on short text, because the five attack classes split the mass.
- `toxicity` = `1 - P(not_cyberbullying)` — total mass on the 5 attack classes.

**All moderation thresholds act on `toxicity`.** Held-out split (9157 samples):

| score | ROC-AUC | recall @2% FP |
|---|---|---|
| `toxicity` | 0.962 | 80.6% |
| `confidence` | 0.854 | 71.0% |

On short text (<60 chars) the gap is far worse: ROC-AUC 0.886 vs 0.593. So
`moderation_agent.decide_action(cls, toxicity, policy, user_blocks)` is the single
source of truth — `app.py`, `serve_agent.py` and `clipboard_monitor.py` all import
it. Do not re-implement the cutoffs locally, and do not re-gate an incoming
verdict on `confidence`; that exact bug silently dropped every WARN alert in the
extension (fixed in v1.3.3).

`POLICY` floors (WARN 0.75 / BLOCK 0.87 / BAN 0.95) are well calibrated *for the
toxicity score* — measured 97.8% precision even on short text. Do not lower them.

## Known remaining limit: short text

Held-out accuracy by text length: `<60 chars` 0.59, `60-100` 0.82, `150+` 0.91.
The dataset is tweets averaging 136 chars, so terse insults like "You are fat and
gross" (toxicity 0.56) still land on ALLOW. This is a data limitation, not a
threshold bug — fixing it needs retraining with short-text augmentation or a
different model, not more tuning. `calibrate.py` is a diagnostic that measures
reliability; note that temperature scaling makes things WORSE here (the model is
over-confident overall, T=2.26), so do not "fix" this with calibration.

## Duplicated keyword lexicon

`TOXIC_KEYWORDS` in `moderation_agent.py` is matched with word boundaries
(`_TOXIC_PATTERNS`), never substring. Loose matching previously fired on "old"
inside *bold/hold/sold* and "kid" inside *kidnapping*: 2.8% benign false positives
for ~no recall gain. Measured strength of the net: ~15% toxic recall at ~2% benign
FP. It is a floor for blatant abuse, deliberately capped at WARN.

`moderation_state.json` is committed live state (per-user block/warning counters) that gets
written by any moderation run. It's easy to dirty the working tree by accident.

## Chrome extension

`extension/manifest.json` is Manifest V3 — service workers, not background pages. Load unpacked
from `extension/` and it silently no-ops unless `serve_agent.py` is up on port 5000. `background.js`
is ~28 KB and carries the batching, rate-limiting, and dedup logic; read it before touching scanning
behavior. `selftest/test_page.html` is the intended manual fixture for verifying scanning.

## Housekeeping

- No linter, formatter, typechecker, or test runner is configured. There is nothing to run as a
  verification gate, so sanity-check changes by executing the module or hitting the endpoint.
- No git repo here — don't assume `git` commands will work, and don't commit unless asked.
- The README doubles as an IEEE report-writing guide (report structure, expected metrics, tips).
  Preserve that section when editing the README; it's project context, not filler.
