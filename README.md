# NVDA Market Intelligence

The service will estimate the probability that NVDA closes higher on its next
trading session. This foundation starts FastAPI, validates configuration,
and exposes GET /health, /ready, and /metrics.

## Setup

Use Python 3.12. Create and activate a virtual environment, then run:

    python -m pip install -r requirements.txt
    python -m pytest -q
    python -m uvicorn src.api:app --port 8000

With Docker Compose 2.24 or newer, run:

    docker compose up --build -d

Visit http://localhost:8000/health. Compose can start in offline mode without
an .env file. Copy .env.example to .env for Compose overrides. For a direct
Python launch, set overrides in the shell environment. Keep actual tokens and
webhooks in private runtime configuration. Use HTTPS for the instructor
endpoint. Local contract tests can use HTTP. Replay configuration is validated
at startup. The listener is planned for a later phase.

Compose mounts dataset/ read-only at /data and creates a persistent /evidence
volume. DATASET_PATH defaults to /data/all_stocks_5yr.csv. That multi-stock file
has a Name column, and the loader keeps only the NVDA rows. A six-column NVDA-only
CSV also works.

## Architecture

| Location | Responsibility |
| --- | --- |
| src/api.py | FastAPI entry point and health check |
| src/settings.py | Runtime configuration and validation |
| src/policy.py | Drift, retraining and promotion thresholds (POLICY_* env overrides) |
| src/logging_config.py | UTC application diagnostics |
| src/data/ | OHLCV loading and cleaning, causal features, and next-session labels |
| src/ml/ | Walk-forward model selection, PSI and rolling Brier drift detection |
| src/operations/ | Deterministic decision agent, retraining and promotion gate, Prometheus metrics; SQLite state store planned |
| src/model.py | Candidate training, SHA-256 addressed artifacts and the serving manifest |
| monitoring/ | Prometheus, Grafana provisioning, alert rules, and Alertmanager Slack configuration |
| .github/workflows/ | Checks, deployment smoke tests, and GHCR publication |

The later lifecycle will record runs and artifacts in MLflow, version datasets
and models with DVC, and use PSI and rolling Brier score to trigger candidate
evaluation. Monitoring is deployed independently of the replay worker.
See [PLAN.md](PLAN.md) for the original plan.

## Docker deployment and monitoring

Run these from the repository root. Stop the stack with the last command when
finished. Named volumes retain API SQLite and evidence, MLflow tracking and
artifacts, Prometheus history, Alertmanager state, and Grafana data.

    docker compose config --quiet
    docker compose build api
    docker compose up -d --wait --wait-timeout 300
    docker compose ps
    docker compose logs --tail 50 api mlflow prometheus grafana
    docker compose down

All services run on CPU. To run a second local stack without port conflicts,
set NVDA_API_PORT, NVDA_MLFLOW_PORT, NVDA_PROMETHEUS_PORT,
NVDA_ALERTMANAGER_PORT and NVDA_GRAFANA_PORT to unused host ports. These
settings leave container ports and service-to-service URLs unchanged. FastAPI writes its SQLite database to
/evidence/state.sqlite3. MLflow uses its own SQLite database and proxied artifact
storage in the MLflow volume. Startup checks use process health. API /ready
returns 503 until a serving model manifest and its hash-verified artifact are
available and SQLite responds.

| Local service | URL |
| --- | --- |
| FastAPI | http://localhost:8000/health |
| API metrics | http://localhost:8000/metrics |
| MLflow | http://localhost:5000 |
| Prometheus targets | http://localhost:9090/targets |
| Prometheus rules | http://localhost:9090/rules |
| Alertmanager | http://localhost:9093 |
| NVDA Operations dashboard | http://localhost:3000/d/nvda-operations |

Grafana starts with local credentials from the environment example. Set a
private password before the first start if this machine is shared. Grafana
persists the initial account and password in its volume.

Prometheus scrapes api:8000 and sends alerts to alertmanager:9093. Grafana uses
the built-in Prometheus datasource. API latency, availability and model metadata
are emitted during normal operation. The replay worker can call the metrics
hooks for accepted receipts, measured PSI, matured Brier scores, data quality
failures and submission failures. The retraining wrapper records attempts and
outcomes around the existing model pipeline. This checkout does not contain an
active replay worker, so it produces no replay measurements. Operational
thresholds in monitoring/alert_rules.yml affect notifications only.

### Slack setup and genuine delivery test

1. In an approved Slack workspace, create or select a Slack app, enable Incoming
   Webhooks, and add a webhook for the intended channel. See
   [Slack Incoming Webhooks](https://docs.slack.dev/messaging/sending-messages-using-incoming-webhooks/).
2. Set SLACK_WEBHOOK_URL in the private .env file. Recreate Alertmanager with
   the following command. Only Alertmanager consumes the webhook.

       docker compose up -d --force-recreate alertmanager

3. For a full-path test in local offline mode with no serving artifact, keep
   the API running and watch for NvdaModelUnavailable in Prometheus and
   Alertmanager. Allow about three minutes for scraping, the two-minute rule
   hold, and grouping. The Slack message should show the alert name, warning
   severity, measured value 0, and UTC start time. If that alert was already
   delivered, test a fresh API availability incident instead. Stop the offline
   API, wait for NvdaApiUnavailable in Slack, then start the API again.

       docker compose stop api
       docker compose start api

4. Save a redacted capture of the delivered message and the corresponding
   Prometheus or Alertmanager alert for assignment evidence. Keep the webhook
   itself out of screenshots, console output and Git. Use compose config
   --quiet when checking configuration with private environment values.

Alertmanager can start with an empty webhook and it will still receive alerts.
Webhook errors cannot stop the API or change any agent decision.

### CI and image delivery

On pushes and pull requests, GitHub Actions installs dependencies, runs Python
lint and tests, validates Compose and monitoring configuration, builds the app
image, and smoke-tests the stack. A successful push to main or a v-prefixed tag
publishes a commit-SHA image to GHCR. Version tags also receive a matching image
tag. The workflow authenticates with the built-in GitHub token.


## SQLite and replay API

The FastAPI service listens on port 8000. GET /health and GET /ready report
liveness and readiness. GET /prediction/latest returns the last attempted
assignment envelope, or 404. GET /agent/status reports the current phase and
last recorded action. GET /metrics exposes Prometheus metrics. GET /model and
GET /agent/events are local inspection extensions for the serving manifest and
recent agent evidence.

Configure DATA_MODE=replay, MARKET_API_URL, MARKET_API_TOKEN, SESSION_ID and
ROLL_NO in the private environment before an instructor replay. The service
automatically polls the instructor's session and bars endpoints and posts to
the instructor's prediction and agent-event endpoints. Offline startup makes
no instructor calls. The SQLite database and exported JSONL files are under
EVIDENCE_PATH. Raw snapshots are archived under snapshots/. SQLite preserves
the exact submitted envelopes, HTTP attempts, receipts, model history, drift
measurements, and retraining jobs across restarts. Keep the evidence volume
when stopping Compose. See [REPLAY.md](REPLAY.md) for the step-by-step replay
execution, evidence and recovery guide.
