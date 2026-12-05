# NVDA Market Intelligence

The service will estimate the probability that NVDA closes higher on its next
trading session. This foundation starts FastAPI, validates configuration,
and exposes GET /health.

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
volume. The existing all_stocks_5yr.csv has a multi-stock schema with a Name
column. Confirm the approved training source and prepare an NVDA-only snapshot
before training. Set DATASET_PATH to that six-column snapshot.

## Architecture

| Location | Responsibility |
| --- | --- |
| src/api.py | FastAPI entry point and health check |
| src/settings.py | Runtime configuration and validation |
| src/policy.py | Source-controlled training defaults |
| src/logging_config.py | UTC application diagnostics |
| src/data/ | Planned ingestion and feature engineering modules |
| src/ml/ | Planned training and evaluation for Logistic Regression and Random Forest |
| src/operations/ | Planned deterministic replay agent, SQLite state store, and Prometheus metrics |
| src/model.py | Existing model and data pipeline code |
| monitoring/ | Existing Prometheus configuration, with Grafana and Alertmanager provisioning planned |
| .github/workflows/ | Foundation tests and image build on push and pull request |

The later lifecycle will record runs and artifacts in MLflow, version datasets
and models with DVC, and use PSI and rolling Brier score to trigger candidate
evaluation. Versioned image publishing, monitoring services, and Slack
delivery will be added with the corresponding implementation phases.
See [PLAN.md](PLAN.md) for the original plan.
