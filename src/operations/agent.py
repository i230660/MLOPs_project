"""Deterministic decision agent: explicit ordered rules, no LLM, same inputs -> same decision."""

import json
import logging

import numpy as np

from src.data.features import FEATURES, build_dataset
from src.data.ingestion import load_replay
from src.ml.drift import assess_psi, complete_rows, rolling_brier
from src.operations.metrics import record_drift

logger = logging.getLogger(__name__)


def decide(records, incumbent, history, policy, session_id="local"):
    """Apply the decision policy to one market snapshot.

    records: raw OHLCV bars available now. incumbent: (artifact, manifest) or None.
    history: earlier decisions; PREDICTED ones by the incumbent feed rolling Brier.
    Returns (decision, rows); rows is None when the data was invalid.
    """
    decision = {"date": None, "status": "ABSTAINED", "reason_code": None, "direction": None,
                "probability_up": None, "model_version": None, "psi": None, "brier": None,
                "triggers": [], "retrain": False, "severe": False}

    def abstain(code, rows=None):
        decision["reason_code"] = code
        return log(decision), rows

    # 1-2. Data validation: any rejected record invalidates the snapshot.
    try:
        bars, rejected = load_replay(records, session_id)
    except ValueError:
        bars, rejected = [], [{"reason": "malformed snapshot"}]
    if rejected:
        decision["rejected"] = rejected
        return abstain("INVALID_DATA")
    rows = build_dataset(bars)
    decision["date"] = rows[-1]["date"]

    # 3. Enough history for the latest features and the PSI monitoring window.
    latest = rows[-1]
    if any(latest[f] is None for f in FEATURES) or len(complete_rows(rows)) < policy.psi_monitor_rows:
        return abstain("INSUFFICIENT_DATA", rows)

    # 4. A usable incumbent.
    if incumbent is None:
        return abstain("MODEL_UNAVAILABLE", rows)
    artifact, manifest = incumbent
    decision["model_version"] = manifest["model_version"]

    # 5-9. Drift against the incumbent's frozen reference.
    reference = artifact["reference"]
    psi = assess_psi(rows, reference, policy)
    served = [d for d in history
              if d["status"] == "PREDICTED" and d["model_version"] == manifest["model_version"]]
    brier = rolling_brier(served, rows, policy, reference["validation_brier"])
    decision["psi"] = {k: psi[k] for k in ("max", "feature", "status", "by_feature")}
    decision["brier"] = brier
    b = brier["value"]
    rules = [  # (hit, trigger code, severe)
        (psi["max"] >= policy.psi_severe, "PSI_SEVERE", True),
        (b is not None and b >= policy.brier_severe, "BRIER_SEVERE", True),
        (psi["max"] >= policy.psi_retrain, "PSI_RETRAIN", False),
        (b is not None and b >= policy.brier_retrain, "BRIER_RETRAIN", False),
        (brier["excess_exceeded"], "BRIER_EXCESS", False),
    ]
    decision["triggers"] = [code for hit, code, _ in rules if hit]
    decision["retrain"] = bool(decision["triggers"])
    decision["severe"] = any(hit and severe for hit, _, severe in rules)
    record_drift(psi["by_feature"], b, decision["retrain"])
    if decision["severe"]:
        return abstain("DRIFT_UNSAFE", rows)

    # 10. Predict with the incumbent.
    try:
        x = np.array([[latest[f] for f in FEATURES]])
        p = float(artifact["model"].predict_proba(x)[0, 1])
        if not 0 <= p <= 1:
            raise ValueError("probability outside [0, 1]")
    except Exception as exc:
        logger.warning("Incumbent prediction failed: %s", type(exc).__name__)
        return abstain("MODEL_UNAVAILABLE", rows)
    decision.update(status="PREDICTED", probability_up=p, direction="UP" if p > 0.5 else "DOWN")
    return log(decision), rows


def log(record):
    logger.info(json.dumps(record, sort_keys=True, default=str))
    return record
