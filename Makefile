# Run from the repository root. Each target runs inside the deployment image with the
# Compose environment and volumes (development CSV at /data, state at /evidence).
.PHONY: up down logs test train train-replay

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f api

test:
	docker compose run --rm --no-deps -e DATA_MODE=offline -e MLFLOW_TRACKING_URI= api python -m pytest -q

# Offline: train and gate a model on the development CSV (DATASET_PATH).
train:
	docker compose run --rm --no-deps api sh -c 'python -m src.operations.retraining "$$DATASET_PATH" "$$EVIDENCE_PATH"'

# Replay: train and gate on the data currently visible in the bar store.
train-replay:
	docker compose run --rm --no-deps api sh -c 'python -m src.operations.retraining "$$EVIDENCE_PATH/state.sqlite3" "$$EVIDENCE_PATH"'
