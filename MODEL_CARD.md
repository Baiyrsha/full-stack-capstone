# Model Card — `fraud` (credit-card transaction fraud scorer)

## Problem & Intended Use

The model takes one card transaction (28 anonymised PCA features `V1..V28` plus `Amount`) and returns a fraud probability (`score`) and a label (`fraud` / `legit`, threshold 0.5).

- **Intended user:** a fraud analyst triaging a review queue. A `fraud` label means "look at this first", not "block it".
- **Intended use:** ranking transactions for human review, and teaching the end-to-end lifecycle (serve, monitor, feedback, retrain) on a small model.
- **Must NOT be used for:**
  - automatically declining payments or freezing accounts with no human in the loop;
  - any portfolio other than the 2013 European cardholder data it was trained on. The PCA features come from that dataset's private transform, and new raw transactions cannot be projected into them;
  - judging individual customers. Labels mark transactions, not people.

## Data

- **Source:** ULB Machine Learning Group / Worldline, "Credit Card Fraud Detection" (OpenML id 1597). 284,807 transactions from two days in September 2013, 492 of them fraud (0.17 %).
- **Licence:** Open Database License (ODbL) v1.0. Raw data is downloaded into `data/raw/`, which is gitignored and not redistributed. Only the derived eval slice is committed.
- **Subsampling:** all 492 frauds plus 15,000 random legit rows (seed 42), giving 15,492 rows with a 3.2 % fraud rate. This keeps training to seconds on a laptop CPU.
- **Split:** 80/20 stratified (`random_state=42`).
  - train: 12,393 rows, 394 frauds;
  - eval: 3,099 rows, 98 frauds, frozen as `data/eval.jsonl`.
- **Known gaps and biases:**
  - The data covers two days, one region and one year. No seasonality, no current fraud patterns.
  - `V1..V28` are PCA components, so features cannot be interpreted and no fairness slice by demographic is possible. There are no demographic fields at all.
  - The 3.2 % fraud rate in train and eval is about 19× the real rate. Precision measured here is optimistic for production (see Failure Modes).
  - `Time` is deliberately not used, because it is seconds since the start of the capture window and means nothing at serving time.

## Serve

- **Versions** (registry `models/fraud/<version>/` = `model.pkl` + `meta.json`, `type: sklearn-pkl`):

  | version | algorithm | AP on eval | precision@0.5 | recall@0.5 |
  |---|---|---|---|---|
  | 1.0.0 (baseline) | StandardScaler + LogisticRegression(class_weight=balanced) | 0.9462 | 0.568 | 0.939 |
  | 1.1.0 | HistGradientBoosting(class_weight=balanced) | 0.9374 | 0.926 | 0.888 |

  `meta.json["type"]` selects the loader (`serving/registry.py::LOADERS`). The model is a native sklearn pickle, not wrapped in a fake ONNX file. The default active version is the highest semver (1.1.0). Switch at runtime with `POST /models/activate/fraud/1.0.0`.
- **Endpoints:**
  - `GET /health`
  - `GET /models`
  - `POST /infer/{name}/{version}`: `version` may be `active`. Body: `{"v":[28 floats],"amount":>=0}`. Returns `prediction_id`, `prediction`, `score`.
  - `GET /metrics`
  - `POST /models/activate/{name}/{version}`
  - `POST /feedback`
- **Footprint:** each `model.pkl` is a few KB to a few hundred KB. The service container measured 221 MiB RSS and the whole stack about 627 MiB (see REPORT.md).

## Monitor

- **Prometheus** scrapes `service:8000/metrics` every 5 s and exposes:
  - `infer_requests_total{model,version,prediction}`
  - `infer_latency_seconds`
  - `http_requests_total{method,path,status}`
  - `feedback_total`
  - `feedback_corrections_total`
- **Grafana dashboard** (`monitoring/grafana-dashboard.json`): inference rate by label, p95 latency, fraud-flag share (domain metric), feedback and correction counters.
- **Alerts** (`monitoring/alerts.yml`):
  - `ServiceDown`;
  - `CorrectionSpike`: more than 5 corrections in 10 minutes.
- **Metric-regression gate** (`make eval`, `scripts/eval.py`):
  - The metric is average precision (PR-AUC), `higher_better`, recomputed on the frozen `data/eval.jsonl`.
  - `regression = (baseline − eval) / baseline` for higher-better, and `(eval − baseline) / baseline` for lower-better.
  - The gate fails (exit 1) only if regression > 0.10, so an improvement never fails it.
  - `--degrade 0.5` proves the gate can fail (AP 0.545, regression 0.424, exit 1).
- **Input-distribution drift** (`make monitor`, `scripts/feedback_stats.py`):
  - PSI of `log_amount = log1p(Amount)` over the last 1,000 logged predictions, against the decile distribution of the training set stored in `metrics/baseline.json`.
  - Flag at PSI > 0.2. With fewer than 100 rows the status is `insufficient_data`.
  - This is independent of the score gate. Inputs can shift while the frozen-eval AP stays the same.

## Feedback

- **Payload:**

  ```json
  POST /feedback
  {"prediction_id": "<id from /infer>", "predicted": "legit", "correct": "fraud", "note": "optional"}
  ```

- **Validation:**
  - `prediction_id` must exist in `logs/predictions.jsonl`, otherwise 404.
  - `predicted` must equal the logged prediction, otherwise 409.
  - `correct` must be a label of that model, otherwise 422.
- **Storage:** an accepted entry is appended as one line to `feedback.jsonl`, with a single fsync'ed write. The file is never rewritten. A torn last line from a crash is skipped by the reader and cannot fuse with the next record.
- **Summary:** `feedback_stats.py` writes `metrics/feedback_stats.json` with:
  - `feedback_entries`, `corrections`, `correction_rate` (share of feedback entries where predicted ≠ correct);
  - `corrected_transitions` (e.g. `fraud->legit`), `corrected_to`, `corrected_from`.
- Feedback is biased toward errors, so `correction_rate` is not accuracy. The retrain signal is which direction gets corrected. A surplus of `fraud->legit` means too many false alarms: raise the threshold or retrain. A surplus of `legit->fraud` means missed fraud.

## Retrain

- **Trigger** (manual review, any of):
  - `CorrectionSpike` fires;
  - `input_drift.status == "flag"`;
  - `corrected_transitions` is dominated by one direction for more than about 50 corrections.
- **Steps:** `make retrain NEW_VERSION=x.y.z`, which runs:
  1. `train.py --feedback --new-version x.y.z`: joins `feedback.jsonl` to the logged inputs and keeps only known labels. It drops any feedback whose input is in the frozen eval set, because that would leak eval into training. It then adds the remaining rows to the original training split and registers a new version. Existing versions and `baseline.json` are never overwritten.
  2. `eval.py --version x.y.z`: the regression gate against the original baseline. On failure, `make` stops here and nothing is activated.
  3. `POST /models/activate/fraud/x.y.z`.
- **Rollback:** `POST /models/activate/fraud/<previous>`.

## Failure Modes

- **False alarms at real prevalence.**
  - Precision@0.5 is 0.57 (1.0.0) and 0.93 (1.1.0), but at 3.2 % fraud.
  - At the real 0.17 % rate, about 19× fewer frauds per legit transaction, the expected precision of 1.0.0 drops to roughly 0.06. Most `fraud` flags would be false.
  - In the simulation, 30 of 31 corrections were `fraud->legit`.
- **Missed fraud.** Recall is about 0.89 to 0.94, so roughly 1 in 10 to 1 in 16 frauds gets `legit`. The service must not be the only control.
- **Concept drift.** Fraud patterns change. The model knows two days of 2013. PSI watches only `Amount`, so a shift in the V-features alone goes undetected.
- **Feedback poisoning and selection bias.** Anyone who can call `/feedback` can inject labels. There is no auth, no rate limit and no de-duplication per `prediction_id`. Only reviewed transactions receive labels, so retraining learns the analysts' sample, not the population.
- **Input validity.** Any 28 floats are accepted, including out-of-range PCA values. Scores on those inputs are extrapolation.
- **Operational.**
  - The prediction log grows without bound.
  - `/feedback` scans it linearly, O(n) per request. That is fine for thousands of rows and slow for millions.
  - The service runs as a single process. Activation state is in memory and resets to the highest semver on restart.
