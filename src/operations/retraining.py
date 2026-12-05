"""Instrument a candidate training and deployment requested by the agent."""

from src.model import current, promote, train
from src.operations.metrics import RETRAIN_ATTEMPTS, record_retrain_outcome


def retrain(root, bars, incumbent=None, revision=None):
    RETRAIN_ATTEMPTS.inc()
    try:
        if incumbent is None:
            model, active_manifest = current(root)
            if model is not None:
                incumbent = model, active_manifest
        manifest = train(root, bars, incumbent=incumbent, revision=revision)
        promoted = promote(root, manifest)
    except Exception:
        record_retrain_outcome("failed")
        raise
    record_retrain_outcome("promoted" if promoted else "rejected")
    return manifest
