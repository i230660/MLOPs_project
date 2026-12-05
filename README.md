# NVDA Market Intelligence

A self-operating ML service that estimates the probability that **NVDA closes higher on
the next trading session**.

For every replay event it does the following on its own:
1. Fetches the visible daily bars.
2. Validates them.
3. Checks for drift.
4. Predicts, or abstains with a reason.
5. Submits the decision.
6. Retrains and gates a new model when drift is detected.

Every step is recorded as evidence. The stack runs with one command:
- FastAPI: the agent and its API
- MLflow: experiment tracking
- DVC: the data and training pipeline
- Prometheus and Alertmanager: metrics and Slack alerts
- Grafana: dashboards

| Document | Contents |
|---|---|
| **README.md** (this file) | What the system is, how to run it, and where every component lives |
| [REPLAY.md](REPLAY.md) | Step-by-step replay operation, the console popup, evidence files, recovery and cloud deployment |
| [DECISIONS.md](DECISIONS.md) | Why each threshold and quality criterion was chosen |
| [PLAN.md](PLAN.md) | The original plan |

---

## Live deployment (AWS)

The full stack runs on AWS EC2 (Sydney, `ap-southeast-2`) from **5 December 2026 for one
week**. It does not depend on the student's laptop. Every link is public HTTPS and opens
from any browser.

| What | URL |
|---|---|
| **Replay console**: enter a dataset or market API URL in the popup to run the agent | https://3.24.154.183.sslip.io |
| API documentation (try every endpoint) | https://3.24.154.183.sslip.io/docs |
| Agent status / latest prediction / performance | [/agent/status](https://3.24.154.183.sslip.io/agent/status) · [/prediction/latest](https://3.24.154.183.sslip.io/prediction/latest) (404 until the first run) · [/performance](https://3.24.154.183.sslip.io/performance) |
| Serving model and readiness | [/model](https://3.24.154.183.sslip.io/model) · [/ready](https://3.24.154.183.sslip.io/ready) |
| Grafana: NVDA Operations dashboard (no login needed to view) | https://grafana.3.24.154.183.sslip.io/d/nvda-operations |
| MLflow: experiment `nvda-direction` | https://mlflow.3.24.154.183.sslip.io |
| Prometheus: targets, rules, alerts | https://prometheus.3.24.154.183.sslip.io/targets · [/rules](https://prometheus.3.24.154.183.sslip.io/rules) · [/alerts](https://prometheus.3.24.154.183.sslip.io/alerts) |
| Alertmanager | https://alertmanager.3.24.154.183.sslip.io |

Notes for the evaluator:
- **The console accepts one run per API start.** After a run, a second URL is refused
  with HTTP 409, so results from different datasets never mix in one session. Results
  stay on the page after the run finishes.
- `sslip.io` is a public DNS service that maps `3.24.154.183.sslip.io` to the server's
  fixed IP. No custom domain is involved.
- The deployment is `make cloud-up`: `compose.yaml` plus
  [deploy/compose.cloud.yaml](deploy/compose.cloud.yaml), with Caddy terminating HTTPS.
  Every service restarts automatically.

---

## 1. Quick start

Requirements: Docker with Compose 2.24 or newer. The development CSV must be in
`dataset/all_stocks_5yr.csv`. It is not in Git.

```sh
cp .env.example .env          # optional for offline use; required values for replay are listed in section 11
docker compose up --build -d  # or: make up
```

Open **http://localhost:8000**. A popup asks for one **URL**:
- **A dataset of daily NVDA bars** (CSV or JSON): replayed day by day through the full
  agent workflow.
- **The live market API base URL:** the instructor's server. Its credentials come from
  `.env`.

The page then shows the following live:
- progress, agent state and drift flag
- the latest prediction
- accuracy, balanced accuracy, Brier score and coverage
- the serving model
- recent agent events

| Make target | What it does |
|---|---|
| `make up` / `make down` / `make logs` | Start, stop, or follow the stack |
| `make test` | Run the full test suite inside the deployment image |
| `make train` | Train and gate a model on the development CSV, then serve it |
| `make train-replay` | Train and gate on the data currently visible in the replay store |
| `make cloud-up` / `make cloud-logs` | The same stack on a cloud VM behind HTTPS ([REPLAY.md §9](REPLAY.md)) |

To stop the stack, run `docker compose down`. **Never add `-v`**, because that deletes the evidence volumes.

---

## 2. Service URLs

| Service | Local URL | What to look at |
|---|---|---|
| Console and API | http://localhost:8000 | Popup, live outputs; `/docs` for the OpenAPI UI |
| MLflow | http://localhost:5000 | Experiment `nvda-direction`: training and retraining runs, metrics, model artifacts |
| Grafana | http://localhost:3000/d/nvda-operations | NVDA Operations dashboard (default login `admin`/`admin` locally) |
| Prometheus | http://localhost:9090/targets, `/rules`, `/alerts` | Scrape health, alert rules, firing alerts |
| Alertmanager | http://localhost:9093 | Alert routing to Slack |

On the cloud VM, the same services are at `https://<vm-ip>.sslip.io`,
`https://grafana.<vm-ip>.sslip.io`, `https://mlflow.…`, `https://prometheus.…` and
`https://alertmanager.…`. See [REPLAY.md §9](REPLAY.md).

---

## 3. Architecture

```mermaid
flowchart LR
  U[Console popup<br/>URL] --> API
  M[(Instructor market API<br/>or dataset simulator)] <-->|session, bars,<br/>predictions, evidence| W
  subgraph api [FastAPI container]
    API[FastAPI routes] --- W[Replay worker]
    W --> A[Deterministic agent<br/>validate, drift, decide]
    W --> T[Training worker<br/>retrain and gate]
    W --> S[(SQLite store<br/>+ JSONL evidence)]
    T --> R[(Model artifacts<br/>SHA-256 addressed)]
  end
  T -->|runs, metrics, artifacts| MLF[MLflow]
  API -->|/metrics| P[Prometheus] --> AM[Alertmanager] --> SL[Slack]
  P --> G[Grafana]
```

| Path | Responsibility |
|---|---|
| `src/api.py` | FastAPI app: console, connect, status, evidence, metrics |
| `src/console.html` | The replay console and URL popup |
| `src/settings.py` | Runtime configuration (connection settings only) |
| `src/policy.py` | **Frozen** drift, retraining and promotion criteria |
| `src/data/ingestion.py` | OHLCV loading, row-level validation and quarantine, dataset parsing |
| `src/data/features.py` | Causal features and next-session labels |
| `src/ml/training.py` | Chronological split, walk-forward model selection, test evaluation, MLflow logging |
| `src/ml/drift.py` | PSI feature drift, rolling Brier and its test against a base-rate baseline |
| `src/ml/calibration.py` | Null calibration of the PSI thresholds (pre-2017 data only) |
| `src/model.py` | Candidate training, SHA-256 artifacts, serving manifest, promotion |
| `src/operations/agent.py` | Deterministic decision rules (no LLM) |
| `src/operations/replay.py` | Replay worker: polling, submission, retries, evidence, drift episodes |
| `src/operations/retraining.py` | Retraining, promotion gate, MLflow run logging, `make train` CLI |
| `src/operations/simulator.py` | In-process instructor-API simulator used for dataset URLs |
| `src/operations/store.py` | SQLite state (WAL): bars, payloads, receipts, events, models, jobs |
| `src/operations/metrics.py` | Prometheus metric definitions |
| `src/serving.py`, `modal_app.py` | Optional stateless model API for Modal (section 12) |
| `monitoring/` | Prometheus config and alert rules, Alertmanager, Grafana provisioning and dashboard |
| `deploy/` | Cloud override (Caddy HTTPS, restart policies) |
| `dvc.yaml` | DVC pipeline: features, then training |
| `tests/` | pytest suite and Compose smoke test |

---

## 4. Data, validation and features

**Source.** The NVDA rows of `dataset/all_stocks_5yr.csv` (2013-02-08 to 2018-02-07, 1,259
sessions). The loader also accepts a six-column NVDA-only CSV.

**Validation is per row, and nothing is ever repaired.** A row is quarantined when any of
these hold:
- a date is missing, malformed or duplicated
- a price is missing, non-finite or not positive
- the volume is negative or not an integer
- the OHLC values are inconsistent (`low ≤ min(open, close) ≤ max(open, close) ≤ high` fails)

A quarantined row stays in the history as a dated gap. Rolling windows and labels never
bridge it.

The agent abstains with `INVALID_DATA` in any of these cases:
- the latest bar is not the event's `as_of`
- any of the 21 bars the latest features need is invalid
- fewer than 90% of the 250 monitored rows are valid

**Features** are causal and unitless, so a rising price level is not mistaken for drift:

| Feature | Definition |
|---|---|
| `ret_1d`, `ret_5d`, `ret_10d` | Close-to-close return over 1, 5 and 10 sessions |
| `vol_5`, `vol_20` | Standard deviation of daily returns over 5 and 20 sessions |
| `hl_range` | (high − low) / close |
| `close_pos` | Where the close sits in the day's range (0.5 on a flat bar) |
| `gap` | Open versus the previous close |
| `volume_z` | Log-volume z-score against the trailing 20 sessions |
| `rsi_14` | 14-session RSI |

**Label.** `target = 1` if the next session's close is higher. The last visible row has
no label. Every row carries `target_date`, the date its label becomes known. That date is
used to train and score only on labels that had matured.

### DVC pipeline

[dvc.yaml](dvc.yaml) defines a two-stage pipeline:

| Stage | Command | Output |
|---|---|---|
| `features` | `python -m src.data.features dataset/all_stocks_5yr.csv dataset/nvda_features.csv --symbol NVDA` | `dataset/nvda_features.csv` |
| `train` | `python -m src.ml.training dataset/nvda_features.csv reports/training.json` | `reports/training.json` (DVC metrics) |

```sh
pip install dvc
dvc repro            # rebuild only stages whose inputs changed
dvc dag              # show the pipeline
dvc metrics show     # validation and test metrics from reports/training.json
git add dvc.lock && git commit -m "Pin data and model pipeline"   # pins the exact data and code hashes
```

`dvc.lock` records the SHA of the raw CSV, the code and the outputs. Anyone can then check
that `dvc repro` reproduces the same features and metrics. To share the data itself:

```sh
dvc remote add -d storage <path or s3://…>
dvc push
```

---

## 5. Model training and evaluation

- **Split.** Chronological 60/20/20 split (train, validation, test). Nothing is shuffled.
- **Model selection.** Candidates are Logistic Regression (scaled inside its own
  pipeline) and Random Forest. The grids are in `src/ml/training.py`, with seed 42.
  - Hyperparameters are chosen by expanding-window walk-forward over the validation
    block, ranked by Brier score.
  - Each fold trains only on labels that had matured before that fold.
  - The test block is touched once: a single refit on train plus validation, then one
    prediction.
- **Metrics.** Brier score (primary), ROC-AUC, and accuracy, precision, recall and F1 at a
  fixed 0.5 threshold.
- **Serving model.** A Random Forest with 300 trees, depth 3 and at least 30 samples per
  leaf, run single-threaded (`n_jobs=1`) for bit-for-bit reproducible probabilities.
  `make train` trains it on all matured labels except a final 100-row holdout, and the
  promotion gate scores it on that holdout.
- **Artifacts.** Saved as `models/<sha256>.pkl` with a manifest under `candidates/`
  recording version, SHA-256, `trained_through`, the validation window, metrics, the data
  hash and the PSI reference. `model-manifest.json` points at the serving model, and its
  hash is checked on every load.

---

## 6. Agent, drift and retraining

The agent is a fixed, ordered rule list. The same inputs always give the same decision.
It stops at the first rule that applies:

| Order | Rule | Decision |
|---|---|---|
| 1 | Data invalid (section 4) | `ABSTAINED / INVALID_DATA` |
| 2 | Too little history for features or the PSI window | `ABSTAINED / INSUFFICIENT_DATA` |
| 3 | No serving model, model trained after `as_of`, or failed prediction | `ABSTAINED / MODEL_UNAVAILABLE` |
| 4 | Severe drift: max PSI ≥ 1.537 or rolling Brier ≥ 0.30 | `ABSTAINED / DRIFT_UNSAFE`, and retrain |
| 5 | Otherwise | `PREDICTED`: direction and `probability_up` from the serving model |

**Drift signals** are frozen in [src/policy.py](src/policy.py) and justified in
[DECISIONS.md](DECISIONS.md):

| Trigger | Statistic | Threshold |
|---|---|---|
| `PSI_RETRAIN` | Max PSI over the 10 features; 5 quantile bins frozen from the model's 750-row reference; latest 250 rows | ≥ **1.165** (null p99) |
| `PSI_SEVERE` | Same statistic | ≥ **1.537** (null p99.9) |
| `BRIER_SKILL` | Last 50 matured forecasts versus the causal base-rate forecast (UP share of the last 60 labels) on the same sessions | Paired gap > 2.326 standard errors (one-sided 1%) |
| `BRIER_EXCESS` | Rolling Brier versus the model's own validation Brier | ≥ +0.05 |
| `BRIER_SEVERE` | Rolling Brier | ≥ 0.30 |

The PSI thresholds come from simulations with no drift, built from 2013–2016 data only.
The simulations resample 43-row blocks, a length chosen automatically from how long the
features stay correlated. To reproduce them, run
`python -m src.ml.calibration dataset/all_stocks_5yr.csv --before 2017-01-01`.

**Drift episodes.** A drift episode is a run of consecutive drift checks that trigger,
under one serving model.
- Its first trigger, and its first severe trigger, are **new actionable alerts**. Each
  queues retraining immediately.
- While the episode continues, retraining is retried only after 20 new labels, and only
  if no job is already queued.
- If there are too few labels (under 100), the request is recorded as `BLOCKED` and
  resumes automatically once enough labels exist.

**Promotion gate.** The candidate and the incumbent are scored on the same latest 100
matured rows, which the candidate never trained on. The candidate is promoted only if
**all** of these hold:
- the data is valid
- there are at least 100 validation rows
- the artifact's SHA-256 matches
- the prediction API contract holds (finite probabilities in [0, 1])
- Brier improves by at least 2% relative to the incumbent
- ROC-AUC drops by no more than 0.01

A failing candidate is rejected and the incumbent keeps serving. Training never uses data
after the current `as_of`, and it runs in a background thread, so it never delays a
forecast.

---

## 7. Replay workflow and evidence

For each OPEN event, the worker:
1. Polls `GET /v1/session` and fetches `GET /v1/bars?limit=750`.
2. Archives the raw snapshot by SHA-256 and checks the event identity.
3. Merges the bars into the store, settles matured forecasts, runs the agent, and records
   a drift check.
4. **Persists the exact payload bytes before** `POST /v1/predictions`.
5. Retries identical bytes on `408`, `429` and `5xx`, respecting `Retry-After`. It never
   retries `401`, `403`, `409` or `422`.
6. Stores the receipt.
7. Posts every agent event (64 KiB or less) to `/v1/agent-events` until the evidence
   cutoff.

After a restart it resumes from SQLite without ever making a second decision for an event.

| Evidence (`/evidence` volume) | Contents |
|---|---|
| `state.sqlite3` | Source of truth: bars, payload bytes, attempts, receipts, events, models, jobs |
| `predictions.jsonl` | Every prediction POST attempt with its payload, status and receipt |
| `agent_events.jsonl` | Every agent event: FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE/REJECT, PREDICT/ABSTAIN, SUBMIT, ERROR |
| `agent_receipts.jsonl` | Every evidence POST attempt and receipt |
| `performance.json` | Accepted, predicted and settled counts; accuracy, balanced accuracy, Brier score, coverage |
| `snapshots/`, `models/`, `candidates/`, `model-manifest.json` | Raw snapshots, artifacts, manifests, serving pointer |

To copy the evidence out, run `docker compose cp api:/evidence ./evidence`. The full
procedure is in [REPLAY.md](REPLAY.md).

---

## 8. MLflow

- **Where.** MLflow runs as the `mlflow` service: a SQLite backend plus proxied artifact
  storage in the `mlflow_data` volume. The API logs to it at `http://mlflow:5000`.
  Outside Compose, set `MLFLOW_TRACKING_URI=http://localhost:5000`, or runs go to
  `./mlruns`.
- **Experiment `nvda-direction`** holds two kinds of run:
  - **Model selection** (`python -m src.ml.training`, also run by `dvc repro`): one run per
    model family, with params, split boundaries, data SHA, validation and test metrics,
    and the full trial grid.
  - **Every retraining or promotion decision** (`make train` and automatic replay
    retraining): params (features, spec, `trained_through`, validation start, data and
    model SHA-256, all `policy_*` criteria), candidate and incumbent metrics, gate
    results, tags (outcome, triggers), and the model file plus manifest as artifacts.
    The run ID is copied into the agent's TRAIN event.
- **Resilience.** MLflow is never on the critical path. If it is unreachable, the run is
  skipped with a warning and the forecast still happens.

---

## 9. Prometheus, Grafana and Alertmanager

**Prometheus** ([monitoring/prometheus.yml](monitoring/prometheus.yml)) scrapes
`api:8000/metrics` every 15 s, evaluates
[monitoring/alert_rules.yml](monitoring/alert_rules.yml), and sends alerts to
Alertmanager.

| Metric | Type | Meaning |
|---|---|---|
| `nvda_predictions_total{status}` | counter | Accepted PREDICTED and ABSTAINED records |
| `nvda_prediction_directions_total{direction}`, `nvda_abstentions_total{reason}` | counter | Accepted directions and abstention reasons |
| `nvda_prediction_probability_up` | histogram | Accepted UP probabilities |
| `nvda_prediction_latency_seconds` | histogram | Event processing time, excluding polling |
| `nvda_feature_psi{feature}` | gauge | Latest PSI per feature |
| `nvda_rolling_brier` | gauge | Rolling Brier on matured forecasts |
| `nvda_drift_detected` | gauge | 1 when the agent's drift decision is active |
| `nvda_model_retrains_total{outcome}`, `nvda_retraining_attempts_total` | counter | Retraining outcomes (promoted, rejected, failed) and attempts |
| `nvda_candidate_decisions_total{decision}` | counter | Gate decisions |
| `nvda_model_available`, `nvda_model_info` | gauge, info | Serving artifact passes hash checks; current version |
| `nvda_data_validation_failures_total` | counter | Snapshots with quarantined or invalid data |
| `nvda_submission_failures_total` | counter | Failed submission attempts |
| `nvda_api_requests_total`, `nvda_api_request_latency_seconds` | counter, histogram | HTTP traffic and latency |

| Alert | Condition | Severity |
|---|---|---|
| `NvdaPsiWarning` | `nvda_feature_psi ≥ 1.165` for 2 min (= `psi_retrain`) | warning |
| `NvdaPsiCritical` | `nvda_feature_psi ≥ 1.537` for 2 min (= `psi_severe`) | critical |
| `NvdaDriftDetected` | `nvda_drift_detected == 1` for 2 min | warning |
| `NvdaBrierCritical` | `nvda_rolling_brier ≥ 0.30` for 2 min (= `brier_severe`) | critical |
| `NvdaRetrainFailed` | A failed retrain in the last 10 min | warning |
| `NvdaApiUnavailable` | API scrape down or absent for 1 min | critical |
| `NvdaModelUnavailable` | `nvda_model_available == 0` for 2 min | warning |

The alert thresholds match the agent's frozen policy, so Slack only hears about
conditions the agent acts on. The rules have unit tests in
[monitoring/alert_rules.test.yml](monitoring/alert_rules.test.yml), run by CI with
`promtool test rules`.

**Grafana** is provisioned automatically. It uses a Prometheus datasource and the
**NVDA Operations** dashboard (`/d/nvda-operations`), with these panels:
- API health, requests and p95 latency
- prediction activity, directions and abstentions, and mean P(UP)
- feature PSI and rolling Brier
- retraining attempts and results, and promotion and rejection
- model availability and serving version
- data-quality failures, submission failures, and event p95 latency

**Alertmanager** groups alerts by name and severity. Critical alerts suppress the
matching warnings, and alerts repeat every 4 h. If `SLACK_WEBHOOK_URL` is set, they are
routed to Slack.

### Slack setup and delivery test
1. In Slack, create an app with **Incoming Webhooks** and add a webhook for your channel.
2. Put it in `.env` as `SLACK_WEBHOOK_URL=…`, then run
   `docker compose up -d --force-recreate alertmanager`. The webhook is written to a
   private file inside the container and is never logged.
3. Trigger a real alert: run `docker compose stop api`, wait about 2–3 minutes for
   `NvdaApiUnavailable` to reach Slack, then run `docker compose start api`. With no
   serving model, `NvdaModelUnavailable` also fires.
4. Save a redacted screenshot of the Slack message and the matching alert in Prometheus
   or Alertmanager. Never show the webhook URL.

---

## 10. API reference

| Method and path | Purpose |
|---|---|
| `GET /` | Replay console with the URL popup |
| `POST /connect` `{"url": …}` | Start the listener on a dataset or the live market API. Only once per process; repeats return 409 |
| `GET /connection` | What the listener is connected to, plus progress. Tokens and URL queries are never shown |
| `GET /agent/status` | `roll_no, last_event_id, state, last_action, model_version, drift_detected, last_receipt_id` |
| `GET /prediction/latest` | Last submitted prediction envelope (404 if none) |
| `GET /performance` | Coverage, accuracy, balanced accuracy and Brier score on settled events |
| `GET /model` | Serving model manifest |
| `GET /agent/events?limit=…` | Recent agent evidence |
| `GET /health`, `GET /ready` | Liveness; readiness (503 until a hash-verified model and the database are available) |
| `GET /metrics` | Prometheus metrics |
| `GET /docs` | Interactive OpenAPI documentation |

---

## 11. Configuration (`.env`)

Copy [.env.example](.env.example) to `.env`, which Git and Docker both ignore. Settings
change **only connections**. The decision criteria are frozen in `src/policy.py`, and
runtime settings cannot override them.

| Variable | Default | Purpose |
|---|---|---|
| `DATA_MODE` | `offline` | `offline` (start from the popup) or `replay` (start the live listener at boot) |
| `ROLL_NO` | — | Your roll number, written into every envelope |
| `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` | — | Live instructor API; required when `DATA_MODE=replay` or when that URL is entered in the popup |
| `DATASET_PATH` | `/data/all_stocks_5yr.csv` | Development history (`dataset/` is mounted read-only at `/data`) |
| `EVIDENCE_PATH` | `/evidence` | Persistent state and evidence volume |
| `POLL_SECONDS`, `BARS_LIMIT` | `5`, `750` | Polling interval and snapshot size |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` in Compose | MLflow server |
| `SLACK_WEBHOOK_URL` | — | Alertmanager's Slack destination |
| `GRAFANA_ADMIN_USER`, `GRAFANA_ADMIN_PASSWORD` | `admin` / `admin` | Grafana admin account; change these on any shared machine |
| `PUBLIC_HOST` | — | Cloud only: e.g. `<vm-ip>.sslip.io` |
| `NVDA_*_PORT` | 8000, 5000, 9090, 9093, 3000 | Host ports, to run a second stack side by side |

Never commit tokens or webhooks. They also never appear in evidence, logs or dashboards.

---

## 12. Testing, CI and deployment

- **Tests.** Run `make test`, or `python -m pytest -q` in a Python 3.12 environment with
  `pip install -r requirements.txt`. The suite covers:
  - data quality, leakage and label maturity, and feature causality
  - walk-forward evaluation
  - PSI and Brier drift, and threshold calibration
  - agent rules and abstentions
  - promotion and rejection, and fallback to the incumbent
  - MLflow logging
  - duplicate and identical-retry submissions, permanent-error handling, and
    lost-response recovery after a restart
  - drift episodes, evidence delivery until the cutoff, and full replay sessions
  - console dataset runs and the model API
- **CI.** [.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every push and pull
  request. It runs:
  - lint and the test suite
  - `docker compose config`
  - `promtool check config` and `promtool test rules`
  - Alertmanager config checks
  - an image build, plus a Compose smoke test (`tests/compose_smoke.py`)

  Pushes to `main` and `v*` tags publish the image to GHCR.
- **Cloud.** `make cloud-up` runs the same stack on a single Linux VM behind Caddy HTTPS,
  with every service restarting after a reboot. Step-by-step instructions are in
  [REPLAY.md §9](REPLAY.md).
- **Optional Modal model API.** `modal deploy modal_app.py` hosts only the model:
  `/health`, `/model`, `/predict` and `/docs`. No popup and no replay. See
  [REPLAY.md §8](REPLAY.md).

---

## 13. Reproducibility and freeze rules

- Seeds are fixed, the Random Forest is single-threaded, and artifacts are SHA-256
  addressed. `dvc.lock` and the MLflow runs record the data and model hashes.
- Thresholds were set only on pre-2017 development data and then frozen. **No source,
  policy or threshold changes after the replay freeze.**
- Forecasts are never created by hand.
- The service never calls external stock-data services during replay.
- It never submits two different decisions for the same event.

## 14. Limitations

- **Small edge.** Daily direction is close to a coin flip, and the model's edge over the
  base rate is small and uncertain.
- **Probabilities are estimates,** not guarantees. Abstentions and drift handling
  reduce, but do not remove, the risk of acting on a changed market.
- **One instrument only.** The system uses only daily NVDA OHLCV history, with no news,
  fundamentals or intraday data.
- **Not investment advice.** Nothing here guarantees returns.
