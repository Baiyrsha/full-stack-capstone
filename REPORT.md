# REPORT — capstone-fraud

## Problem Statement

Card issuers need to decide which of thousands of daily transactions a human fraud analyst should look at first. This system scores a single card transaction (28 anonymised PCA features plus amount) with a fraud probability. It returns a `fraud` / `legit` label for a review queue and lets the analyst send back the true outcome through `POST /feedback`, so the service can learn where it is wrong. The user is the analyst, not the cardholder. The system prioritises review; it does not block payments. The single judged metric is **average precision (PR-AUC) on a frozen held-out set, `higher_better`**. Accuracy is meaningless at a 3 % positive rate, and AP measures how well frauds are ranked above legit transactions.

## What I Built

- **Model:**
  - Two versions trained on the ULB/Worldline credit-card fraud data (OpenML 1597, subsampled to 15,492 rows):
    - `fraud/1.0.0`: logistic regression, the baseline;
    - `fraud/1.1.0`: histogram gradient boosting.
  - Both are stored as `model.pkl` + `meta.json` (`type: sklearn-pkl`) in `models/<name>/<version>/`.
  - `scripts/train.py` reproduces both versions and the baseline from scratch. A rerun gave the same AP, 0.9462.
- **P1 platform reuse:**
  - the canonical endpoints `/health`, `/models`, `/infer/{name}/{version}`, `/metrics`, `/models/activate/{name}/{version}`;
  - a semver registry with lazy loading and runtime activation;
  - `docker-compose.yml` with `platform: linux/arm64` for service, Prometheus (9090) and Grafana (3000), with a provisioned datasource and dashboard;
  - the canonical Makefile targets.
- **Feedback loop:**
  - Every `/infer` appends `{prediction_id, ts, model, version, input, log_amount, prediction, score}` to `logs/predictions.jsonl` and returns the `prediction_id`.
  - `POST /feedback` checks that the id exists (otherwise 404) and that `predicted` matches the logged prediction (otherwise 409), then appends to `feedback.jsonl`. Writes are append-only, one fsync'ed write per line, and torn-line safe.
  - `make monitor` summarises corrections and checks input drift.
  - `feedback_total` and `feedback_corrections_total` are on `/metrics`.
- **Distinction items done:**
  - `make retrain NEW_VERSION=x.y.z`: retrains on feedback, drops feedback rows that overlap the eval set, registers a new version, and activates it only if the gate passes. Tested end-to-end with 1.2.0, then removed.
  - Prometheus alert `CorrectionSpike` fired during the simulation.
  - CI: `.github/workflows/ci.yml` runs the tests and `make eval`, and builds the arm64 image.

## What I Measured

| quantity | value |
|---|---|
| baseline (`metrics/baseline.json`) | AP = 0.9462, `higher_better`, n = 3,099, seed 42, model fraud/1.0.0 |
| `make eval` | AP = 0.9462, regression = 0.0000, **PASS** (identical on rerun) |
| candidate 1.1.0 vs baseline | AP = 0.9374, regression = +0.0093, PASS |
| gate failure proof `eval.py --degrade 0.5` | AP = 0.5449, regression = +0.4241, **FAIL**, exit 1 |
| direction logic | unit-tested: an MAE that falls (lower_better) passes, a rise >10 % fails |
| input drift, PSI(`log_amount`), last 1,000 predictions, normal replay | **0.0626 → pass** (threshold 0.2) |
| input drift with Amount ×8 (`simulate.py --shift 8`) | PSI = 1.9022 → **flag** |
| feedback (1,501 logged predictions, 31 feedback entries) | correction_rate = 1.0 (simulation only reports mistakes) |
| corrected-class distribution | `fraud->legit` 30, `legit->fraud` 1, so corrected_to: legit 30, fraud 1 |
| bench (`make bench`, 200 sequential requests) | p50 51.6 ms, p95 71.8 ms, 18.7 req/s (under arm64 emulation, see below) |

The feedback signal is actionable. 30 of 31 corrections are false alarms from 1.0.0, which matches its precision@0.5 of 0.568 on eval. The retrain signal therefore says "too many false positives", and the fix is the already-registered 1.1.0 (precision 0.926) or a higher threshold. It does not call for more fraud recall. A correction_rate of 1.0 is expected and is not an accuracy estimate: the simulated analyst, like real users, only reports mistakes.

The PR body should paste the audit terminal output (checks 1–6).

## Where It Is Weak

- **Local-only, no cloud deploy.** The floor is a clean-clone `docker compose up` on a 16 GB machine, and that is all I did. I did not deploy to Hugging Face Spaces, Fly.io or Render. If I did:
  - the in-memory active version and the JSONL logs would be lost on every restart, because free tiers have ephemeral disks;
  - cold starts would add seconds;
  - Grafana would not fit the free memory ceiling.
- **Not measured on a real iMac.** Every number above was measured on an x86_64 Windows host with 16 GB RAM running the `linux/arm64` images under QEMU emulation through Docker Desktop. Latency on a native Apple Silicon iMac should be several times lower. Memory should be similar.
- **Data:**
  - two days of 2013 European transactions;
  - anonymised PCA features, so no interpretability and no fairness slice is possible;
  - subsampled to 3.2 % fraud, so precision is optimistic by about 19× in prevalence terms.
- **Cold start of feedback.** Real labels arrive days later, after chargebacks. Until then the retrain signal is empty. In the test run the leakage guard dropped every simulated correction, because the simulation replays eval rows, so 1.2.0 trained on zero new rows.
- **Drift coverage.** PSI watches one feature (`Amount`). A shift in V1..V28 alone would go unseen.
- **Security and scale:**
  - `/feedback` has no auth or rate limit, so labels can be poisoned;
  - the prediction log is scanned linearly per feedback request and grows without rotation;
  - the service runs as a single uvicorn process.
- **Team requirement.** The brief requires a team of 2–3, each owning a subsystem. Fill in before submission:

  | member | subsystem owned |
  |---|---|
  | _TODO_ | serving (`app.py`, `registry.py`, `jsonl.py`) |
  | _TODO_ | eval and monitoring (`eval.py`, `feedback_stats.py`, `features.py`, Prometheus/Grafana) |
  | _TODO_ | data, training and retrain (`train.py`, `simulate.py`, `make retrain`) |

## Hardware constraints (16 GB)

Measured with `docker stats --no-stream`, with the full stack resident after about 2,000 requests:

| container | memory (RSS) |
|---|---|
| service (FastAPI + both sklearn models) | 220.7 MiB |
| prometheus | 122.6 MiB |
| grafana | 283.7 MiB |
| **total** | **≈ 627 MiB** |

That is under 4 % of 16 GB, which leaves more than 15 GB of headroom. No Ollama or LLM is used. Training runs on the host, on CPU only, in under a minute and within a few hundred MB of RAM. The model artifacts are under 1 MB in total.
