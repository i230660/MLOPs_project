"""Chronological holdout metrics and the existing promotion gate."""

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss

from src.policy import MAXIMUM_BASELINE_EXCESS, MAXIMUM_INCUMBENT_EXCESS


def evaluate_candidate(fit, x, y, split, val_start, incumbent):
    probs = fit.predict_proba(x[split:])[:, 1]
    actual = y[split:]
    baseline = float(np.clip(y[max(0, split-60):split].mean(), .05, .95))
    metrics = {"brier": brier_score_loss(actual, probs),
               "baseline_brier": brier_score_loss(actual, np.full(len(actual), baseline)),
               "accuracy": accuracy_score(actual, probs > .5)}
    if len(set(actual)) == 2:
        metrics["balanced_accuracy"] = balanced_accuracy_score(actual, probs > .5)
    gate = {
        "maximum_baseline_excess": MAXIMUM_BASELINE_EXCESS,
        "maximum_incumbent_excess": MAXIMUM_INCUMBENT_EXCESS,
    }
    if incumbent and incumbent[1]["trained_through"] <= val_start:
        metrics["incumbent_brier"] = brier_score_loss(
            actual, incumbent[0]["pipeline"].predict_proba(x[split:])[:, 1])
    passed = (incumbent is None or (
        metrics["brier"] <= metrics["baseline_brier"] + gate["maximum_baseline_excess"]
        and metrics["brier"] <= metrics.get("incumbent_brier", 1) + gate["maximum_incumbent_excess"]
        and (metrics.get("incumbent_brier") is not None or metrics["brier"] <= metrics["baseline_brier"])
    ))
    return metrics, gate, bool(passed)
