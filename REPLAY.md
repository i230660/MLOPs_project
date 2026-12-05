# Replay execution guide

This guide covers running the NVDA service against the instructor replay, what it does
in each phase, where its evidence goes, and how to recover from an interruption.
Commands are run from the repository root. `make` targets wrap `docker compose`. On a
machine without `make`, run the command shown next to each target.

## 1. Before the replay (freeze)

1. Run the tests and train the first model on the development CSV:

   ```sh
   make test     # docker compose run --rm --no-deps api python -m pytest -q
   make train    # docker compose run --rm --no-deps api sh -c 'python -m src.operations.retraining "$DATASET_PATH" "$EVIDENCE_PATH"'
   ```

   `make train` writes `models/`, `candidates/` and `serving.json` to the evidence
   volume and logs the run to MLflow. If you skip it, the service queues a
   `BOOTSTRAP` retraining job when it starts and trains the same model while the
   session is `WAITING`.
2. Commit everything, tag the commit and stop changing code. The decision criteria are
   the frozen defaults in [src/policy.py](src/policy.py). Replay and training use
   `Policy()` and ignore `POLICY_*` environment variables. Do not tune anything on
   replay data.
3. Keep secrets out of Git. Put them only in `.env`, which is git- and docker-ignored.

## 2. Configuration (`.env`)

| Key | Replay value |
|---|---|
| `DATA_MODE` | `replay` |
| `ROLL_NO` | your roll number, e.g. `22I-0123` |
| `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` | from the instructor |
| `DATASET_PATH` | `/data/all_stocks_5yr.csv` (the `dataset/` folder is mounted read-only at `/data`; only `Name == NVDA` rows are used) |
| `POLL_SECONDS` | `5` |
| `BARS_LIMIT` | `750` |
| `EVIDENCE_PATH` | `/evidence` (named volume) |
| `SLACK_WEBHOOK_URL` | optional, for alerts |

The bearer token is sent only in the `Authorization` header and is never logged,
exported or written to evidence.

## 3. Start

```sh
make up          # docker compose up --build -d
make logs        # docker compose logs -f api
```

Open **http://localhost:8000**. The replay console opens a popup with one field, **URL**.
Enter it and choose **Run**.

- **A dataset URL** (CSV with `date,open,high,low,close,volume`, a multi-stock CSV with a
  `Name` column, or JSON bars) is downloaded once, up to 50 MB.
  - It is replayed one trading day at a time, starting after the development data ends,
    through the exact workflow in section 4: validation, drift checks, the decision, the
    payload persisted before submission, receipts, evidence, retraining and settlement.
  - An in-process simulator of the instructor API drives it. It makes no network calls
    and repairs nothing.
  - A file in the repository's `dataset/` folder also works: enter `/data/<file>.csv`.
- **Any other URL** is treated as the live market API base URL. `ROLL_NO`,
  `MARKET_API_TOKEN` and `SESSION_ID` are read from `.env`, and the popup says which ones
  are missing.

The page refreshes every 3 seconds. It shows:
- progress (days done of the total)
- agent state, last event, drift flag and last receipt
- the latest prediction (direction, P(up), reason, model, snapshot hash)
- coverage, accuracy, balanced accuracy and Brier score
- the serving model
- the last 30 agent events

Only the data source can be entered; decision criteria stay frozen in the code. Tokens
and URL query strings are never shown or logged. A second run is refused with HTTP 409,
so restart the container to run another dataset.

If the container restarts mid-run, enter the same URL again. The run resumes from the
stored evidence, and stored payloads are resent unchanged. If `.env` already sets
`DATA_MODE=replay` with credentials, the listener starts by itself and the page only
shows the outputs.

## 4. What happens in each phase

The worker polls `GET /v1/session` every `POLL_SECONDS` and respects `Retry-After`.

**Startup.** The service seeds the bar store from `DATASET_PATH`. If that fails it logs
`ERROR DATASET_UNAVAILABLE`. If there is no serving model and none was requested, it
queues a bootstrap retraining job.

**WAITING.** It loads the warm-up bars once, and the training worker builds a model if
one is needed. It makes no forecasts.

**OPEN**, once per `event_id`:

1. If a prediction for this event is already stored, the stored bytes are resent. It
   never makes a second decision.
2. It fetches `GET /v1/bars?limit=750` and archives the raw snapshot as
   `snapshots/<sha256>.json`.
3. Structural check: the snapshot must be a list of 1–1500 bars that can be hashed.
   Otherwise the event ends in `ABSTAINED / INVALID_DATA` with `VALIDATE FAILED`.
4. Bars are merged into the store. Within the snapshot's date range, the latest
   snapshot wins. Invalid rows are quarantined as gaps and never filled
   (`VALIDATE QUARANTINED`).
5. Earlier forecasts are settled against the valid closes now visible, and
   `performance.json` is refreshed.
6. The deterministic agent ([src/operations/agent.py](src/operations/agent.py)) checks
   its rules in this order and stops at the first one that applies:
   `INVALID_DATA` (latest bar not `as_of`, a gap in the 21-bar feature window, or under
   90% valid rows in the 250-row monitoring window), then `INSUFFICIENT_DATA`, then
   `MODEL_UNAVAILABLE`, then `DRIFT_UNSAFE` (PSI ≥ 1.537 or rolling Brier ≥ 0.30).
   Otherwise it predicts with the incumbent. A retrain-level trigger does not change the
   forecast; it is handled as a drift episode:
   - `PSI_RETRAIN`: PSI ≥ 1.165.
   - `BRIER_SKILL`: significantly worse than the 60-label base-rate forecast.
   - `BRIER_EXCESS`: validation Brier + 0.05 or more.

   The first detection of an episode, and its first severe check, is a new alert and
   queues retraining at once. While the episode continues, it retries only after 20 new
   labels and only if no job is queued.
7. The payload is written to SQLite **before** `POST /v1/predictions`. It includes the
   model SHA-256 and the canonical snapshot SHA-256 (`null` if the snapshot cannot be
   hashed).
8. Submission:
   - `201`/`200` with a valid receipt: the receipt is stored.
   - `408`, `429`, `5xx` or a timeout: the identical bytes are retried after
     `Retry-After` or back-off, until the event deadline.
   - `401`, `403`, `409` or `422`: terminal, never retried.
9. Every step is also recorded as an agent event (FETCH, VALIDATE, DRIFT_CHECK,
   RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE/REJECT, PREDICT/ABSTAIN, SUBMIT,
   ERROR). A separate thread posts these to
   `/v1/agent-events`. Each event is at most 64 KiB, and events are sent in order with
   the same retry rules.

**Retraining** runs in a background worker and never blocks a forecast. It needs at
least 100 labelled rows. If there are too few, it records `RETRAIN_REQUESTED BLOCKED`
and resumes on its own once enough labels exist. Training only ever uses data up to the current `as_of`. The candidate is
promoted only if it passes all of these checks on the same 100-row holdout as the
incumbent:
- the data is valid
- the SHA-256 matches
- the API contract holds
- Brier improves by at least 2%
- AUC drops by no more than 0.01

The PROMOTE/REJECT event records old and new model versions and the gate figures, and
the run is logged to MLflow.

**FINISHED.** It fetches the final snapshot, settles all forecasts, writes the final
`performance.json`, then keeps delivering pending evidence until
`evidence_deadline_utc`, or for 10 minutes if no deadline is given.

## 5. Evidence (under `EVIDENCE_PATH`)

| File | Contents |
|---|---|
| `state.sqlite3` | source of truth: payload bytes, attempts, receipts, bars, models, jobs |
| `predictions.jsonl` | every prediction POST attempt and its receipt |
| `agent_events.jsonl` | every agent event |
| `agent_receipts.jsonl` | every evidence POST attempt and its receipt |
| `performance.json` | accepted / predicted / settled, accuracy, balanced accuracy, Brier, coverage |
| `snapshots/` | raw bar snapshots by SHA-256 |
| `models/`, `candidates/`, `serving.json` | artifacts, manifests and the serving pointer |

The JSONL files are regenerated from SQLite after every tick. Preserve them as they are
and do not edit them. Copy them out with:

```sh
docker compose cp api:/evidence ./evidence
```

## 6. Interruptions and recovery

- **Crash or restart.** `docker compose restart api`, or `make up`, resumes from
  `state.sqlite3`:
  - A stored but unconfirmed prediction is resent byte for byte.
  - If the server had accepted it before the crash, it answers `200`, which is stored
    as the receipt.
  - Unfinished retraining jobs resume.
  - Undelivered events are still pending.
- **Never** run `docker compose down -v` during or after a replay. It deletes the
  evidence volume.
- **Network or server errors.** The worker logs `ERROR <ExceptionName>` and keeps
  polling. Transient errors are retried and permanent ones are recorded as terminal.
- **Missed deadline.** No new decision is made after an event's deadline. A stored
  prediction without a receipt is resent once with identical bytes, only to recover a
  receipt the server may already have issued. It is never retried in a loop.

## 7. Verify

```sh
curl -s localhost:8000/agent/status
curl -s localhost:8000/prediction/latest
docker compose exec api python -c "import json;print(json.load(open('/evidence/performance.json')))"
docker compose exec api sh -c 'wc -l /evidence/*.jsonl'
```

MLflow runs are at http://localhost:5000, Grafana at http://localhost:3000 and
Prometheus alerts at http://localhost:9090/alerts. The PSI alerts use the same
calibrated thresholds as the agent: warning ≥ 1.165, critical ≥ 1.537.

## 8. Model API on Modal

[modal_app.py](modal_app.py) hosts **only the model** on [Modal](https://modal.com). The
replay agent and its popup always run from the repository with Docker Compose.

At image build, Modal trains and gates the model from the development CSV with the same
command as `make train`. The build fails if the model does not pass the gate. The hosted
app is stateless: no replay listener, console, database or credentials.

```sh
pip install modal                      # once
python -m modal setup                  # once: signs this machine in to your Modal account
python -m modal deploy modal_app.py    # prints https://<workspace>--nvda-model-api-web.modal.run
```

| Endpoint | Returns |
|---|---|
| `GET /health` | `{"status": "ok", "model_available": true}` |
| `GET /model` | the serving manifest: version, SHA-256, trained_through, validation metrics, spec |
| `POST /predict` | the agent's decision for `{"bars": [...], "as_of": "YYYY-MM-DD"}`, either `PREDICTED` with direction and `probability_up`, or `ABSTAINED` with a reason code, plus PSI drift and quarantined rows |
| `GET /docs` | interactive OpenAPI page for trying the endpoints |

`/predict` runs the same validation, drift and abstention rules as the replay, and needs
about 271 daily bars to predict. With fewer it abstains with `INSUFFICIENT_DATA`. The app
scales to zero when idle, so the first call after a pause takes a few seconds.

## 9. Cloud deployment (one week, no laptop needed)

The full Compose stack runs unchanged on one Linux VM.
[deploy/compose.cloud.yaml](deploy/compose.cloud.yaml) adds two things:
- Caddy as the only public entry point, with HTTPS certificates obtained automatically.
- `restart: unless-stopped` on every service, so the stack comes back after a crash or reboot.

**1. Create the VM.** Any provider works, including student credits from the GitHub
Student Developer Pack or Azure for Students.
- Ubuntu 24.04, at least **2 vCPU and 4 GB RAM** (8 GB is more comfortable), 30 GB disk.
- Give it a **static public IP**.
- Allow inbound TCP **22, 80 and 443** only.

**2. Install Docker and get the code** (over SSH):

```sh
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER && newgrp docker
sudo apt-get install -y make git
git clone <your repository URL> nvda && cd nvda
```

**3. Copy the development CSV**, which is not in Git. Run this from your laptop:

```sh
scp dataset/all_stocks_5yr.csv <user>@<vm-ip>:~/nvda/dataset/
```

**4. Configure** `.env` on the VM (`cp .env.example .env`, then edit):

```sh
ROLL_NO=<your roll number>
DATA_MODE=offline                        # the instructor starts runs from the console popup
PUBLIC_HOST=<vm-ip>.sslip.io             # e.g. 203.0.113.5.sslip.io; resolves to the VM, no domain needed
GRAFANA_ADMIN_PASSWORD=<a strong password>
SLACK_WEBHOOK_URL=<your webhook>         # for the Alertmanager-to-Slack evidence
```

**5. Start the stack:**

```sh
make train       # optional: serve a trained model from the start
make cloud-up    # docker compose -f compose.yaml -f deploy/compose.cloud.yaml up --build -d
```

**6. Check it, then send these links to your instructor:**

| What | URL |
|---|---|
| Replay console and popup, plus the API (`/health`, `/agent/status`, `/metrics`, `/docs`) | `https://<vm-ip>.sslip.io` |
| Grafana dashboards (view without login) | `https://grafana.<vm-ip>.sslip.io` |
| MLflow runs and model artifacts | `https://mlflow.<vm-ip>.sslip.io` |
| Prometheus metrics and alert rules | `https://prometheus.<vm-ip>.sslip.io` |
| Alertmanager | `https://alertmanager.<vm-ip>.sslip.io` |

The first request to each hostname can take a few seconds while Caddy gets its
certificate. To follow the logs, run `make cloud-logs`.

**During the week:**
- **The popup is public.** The first URL anyone submits starts the run, and later
  attempts are refused until the API restarts.
- **Prometheus, Alertmanager and MLflow have no login.** Anyone with the links can view
  them, and MLflow and Alertmanager also allow changes (deleting runs, silencing alerts).
  Only share the links with your instructor.
- **Rebooting the VM is safe.** Every service restarts by itself and the evidence volumes
  are kept. Never run `docker compose down -v`.
- **Afterwards:** download the evidence first, then delete the VM:

  ```sh
  docker compose cp api:/evidence ./evidence
  ```
