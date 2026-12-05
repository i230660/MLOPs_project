"""Process metrics and bounded-cardinality hooks for the replay agent."""

import json
import math
from hashlib import file_digest
from pathlib import Path

from prometheus_client import Counter, Gauge, Histogram, Info

from src.data.features import FEATURES

API_REQUESTS = Counter("nvda_api_requests_total", "HTTP requests", ("route", "method", "status"))
API_LATENCY = Histogram("nvda_api_request_latency_seconds", "HTTP request latency", ("route", "method"))
PREDICTIONS = Counter("nvda_predictions_total", "Accepted decisions", ("status",))
DIRECTIONS = Counter("nvda_prediction_directions_total", "Accepted forecast directions", ("direction",))
PROBABILITY = Histogram("nvda_prediction_probability_up", "Accepted UP probabilities",
                        buckets=(0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1))
ABSTENTIONS = Counter("nvda_abstentions_total", "Accepted abstentions", ("reason",))
PSI = Gauge("nvda_feature_psi", "Latest feature PSI", ("feature",))
BRIER = Gauge("nvda_rolling_brier", "Latest rolling Brier after minimum sample requirements")
DRIFT = Gauge("nvda_drift_detected", "Current drift decision")
RETRAINS = Counter("nvda_model_retrains_total", "Completed retrain outcomes", ("outcome",))
RETRAIN_ATTEMPTS = Counter("nvda_retraining_attempts_total", "Started retraining attempts")
CANDIDATES = Counter("nvda_candidate_decisions_total", "Candidate gate decisions", ("decision",))
AVAILABLE = Gauge("nvda_model_available", "Serving model artifact passes manifest checks")
VERSION = Info("nvda_model", "Current model version")
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total", "Invalid market snapshots")
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed submission attempts")
PREDICTION_LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing latency")

REASONS = ("INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE")

for status in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(status)
for direction in ("UP", "DOWN"):
    DIRECTIONS.labels(direction)
for reason in REASONS:
    ABSTENTIONS.labels(reason)
for outcome in ("promoted", "rejected", "failed"):
    RETRAINS.labels(outcome)
for decision in ("promoted", "rejected"):
    CANDIDATES.labels(decision)
BRIER.set(float("nan"))


def record_accepted_prediction(payload: dict) -> None:
    """Call once after persisting an accepted receipt."""
    status = payload["status"]
    if status == "PREDICTED":
        direction = payload["direction"]
        probability = float(payload["probability_up"])
        if direction not in ("UP", "DOWN") or not 0 <= probability <= 1:
            raise ValueError("Invalid forecast metrics")
        DIRECTIONS.labels(direction).inc()
        PROBABILITY.observe(probability)
    elif status == "ABSTAINED" and payload["reason_code"] in REASONS:
        ABSTENTIONS.labels(payload["reason_code"]).inc()
    else:
        raise ValueError("Invalid accepted decision")
    PREDICTIONS.labels(status).inc()


def record_drift(feature_psi: dict[str, float], brier: float | None, detected: bool) -> None:
    """Supply PSI on eligible samples and Brier on matured outcomes only."""
    if feature_psi.keys() - set(FEATURES):
        raise ValueError("Unknown monitored feature")
    if any(not math.isfinite(value) or value < 0 for value in feature_psi.values()):
        raise ValueError("PSI values must be finite and nonnegative")
    if brier is not None and not 0 <= brier <= 1:
        raise ValueError("Brier score must be in [0, 1]")
    for feature in FEATURES:
        PSI.labels(feature).set(feature_psi.get(feature, float("nan")))
    BRIER.set(float("nan") if brier is None else brier)
    DRIFT.set(int(detected))


def record_retrain_outcome(outcome: str) -> None:
    if outcome not in ("promoted", "rejected", "failed"):
        raise ValueError("Invalid retraining outcome")
    RETRAINS.labels(outcome).inc()
    if outcome != "failed":
        CANDIDATES.labels(outcome).inc()


def refresh_model(root: Path) -> str | None:
    """Read the serving pointer and verify its referenced artifact without deserializing it."""
    version = None
    try:
        manifest = json.loads((root / "model-manifest.json").read_bytes())
        artifact = (root / manifest["model_path"]).resolve()
        candidate_version = manifest["model_version"]
        if artifact.is_relative_to(root.resolve()) and isinstance(candidate_version, str) and candidate_version:
            with artifact.open("rb") as handle:
                if file_digest(handle, "sha256").hexdigest() == manifest["model_sha256"]:
                    version = candidate_version
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        pass
    AVAILABLE.set(int(version is not None))
    VERSION.info({"version": version or "unavailable"})
    return version
