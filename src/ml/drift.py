"""PSI feature drift and rolling Brier performance monitoring. Pure functions."""

import math
from bisect import bisect_right

import numpy as np

from src.data.features import FEATURES


def complete_rows(rows):
    return [r for r in rows if all(r[f] is not None for f in FEATURES)]


def _fractions(values, edges, smoothing):
    """Smoothed share of values per bin; bin i holds edges[i-1] <= v < edges[i]."""
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return (counts + smoothing) / (counts.sum() + smoothing * len(counts))


def psi(expected, actual):
    expected, actual = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def level(value, warning, retrain, severe, ok):
    if value >= severe:
        return "severe"
    if value >= retrain:
        return "retrain"
    return "warning" if value >= warning else ok


def fit_reference(rows, validation_brier, policy):
    """Freeze quantile bin edges and expected shares from the last reference window.

    The result is stored with the model and never refit while that model serves.
    """
    window = complete_rows(rows)[-policy.psi_reference_rows:]
    if len(window) < policy.psi_reference_rows:
        raise ValueError(f"PSI reference needs {policy.psi_reference_rows} complete rows, "
                         f"found {len(window)}")
    features = {}
    for name in FEATURES:
        values = np.array([r[name] for r in window])
        inner = np.linspace(0, 1, policy.psi_bins + 1)[1:-1]
        edges = np.unique(np.quantile(values, inner))  # ties collapse duplicate edges
        features[name] = {"edges": edges.tolist(),
                          "expected": _fractions(values, edges, policy.psi_smoothing).tolist()}
    return {"start": window[0]["date"], "end": window[-1]["date"], "rows": len(window),
            "validation_brier": float(validation_brier), "features": features}


def assess_psi(rows, reference, policy):
    """PSI per feature over the latest monitoring window, using the frozen reference bins."""
    window = complete_rows(rows)[-policy.psi_monitor_rows:]
    if len(window) < policy.psi_monitor_rows:
        return None
    by_feature = {}
    for name, ref in reference["features"].items():
        actual = _fractions(np.array([r[name] for r in window]), np.array(ref["edges"]),
                            policy.psi_smoothing)
        by_feature[name] = psi(ref["expected"], actual)
    worst = max(by_feature, key=by_feature.get)
    return {"max": by_feature[worst], "feature": worst, "by_feature": by_feature,
            "status": level(by_feature[worst], policy.psi_warning, policy.psi_retrain,
                            policy.psi_severe, "normal"),
            "rows": len(window), "start": window[0]["date"], "end": window[-1]["date"]}


def baseline_probabilities(rows, dates, labels):
    """Causal base-rate forecast for each session date: the UP share of the latest `labels`
    labels observable at that session (target_date <= date), clipped to [0.05, 0.95].
    None when no label was observable yet."""
    known = sorted((r["target_date"], r["target"]) for r in rows
                   if r.get("target") is not None and r.get("target_date"))
    seen = [day for day, _ in known]
    ups = np.concatenate([[0], np.cumsum([y for _, y in known])])
    result = {}
    for day in dates:
        k = bisect_right(seen, day)
        lo = max(0, k - labels)
        result[day] = float(np.clip((ups[k] - ups[lo]) / (k - lo), .05, .95)) if k else None
    return result


def rolling_brier(predictions, rows, policy, reference_brier=None):
    """Brier over the latest matured predictions, and its paired test against the baseline.

    A prediction made at session d matures only when `rows` (the data available
    now) contains d's next-session label. Later predictions for the same date replace
    earlier ones. skill_exceeded: on the same matured sessions, the model's mean Brier
    exceeds the causal base-rate forecast's by more than brier_skill_z standard errors
    of the paired per-session difference.
    """
    outcomes = {r["date"]: r["target"] for r in rows if r["target"] is not None}
    latest = {p["date"]: p for p in predictions}
    matured = sorted((day, p["probability_up"], p.get("truth", outcomes.get(day)))
                     for day, p in latest.items() if p.get("truth", outcomes.get(day)) is not None)
    window = matured[-policy.brier_window:]
    result = {"value": None, "status": "insufficient", "matured": len(matured),
              "window": len(window), "reference": reference_brier, "excess": None,
              "excess_exceeded": False, "baseline": None, "skill_gap": None,
              "skill_limit": None, "skill_exceeded": False}
    if len(matured) < policy.brier_min_predictions:
        return result
    value = float(np.mean([(p - y) ** 2 for _, p, y in window]))
    result["value"] = value
    if reference_brier is not None:
        excess = round(value - reference_brier, 12)  # avoid 0.3 - 0.25 = 0.04999...
        result.update(excess=excess, excess_exceeded=excess >= policy.brier_max_excess)
    base = baseline_probabilities(rows, [day for day, _, _ in window], policy.brier_baseline_labels)
    if all(base[day] is not None for day, _, _ in window):
        diff = np.array([(p - y) ** 2 - (base[day] - y) ** 2 for day, p, y in window])
        gap = round(float(diff.mean()), 12)
        limit = round(policy.brier_skill_z * float(diff.std(ddof=1)) / math.sqrt(len(diff)), 12)
        result.update(baseline=float(np.mean([(base[day] - y) ** 2 for day, _, y in window])),
                      skill_gap=gap, skill_limit=limit, skill_exceeded=bool(gap > limit))
    result["status"] = ("severe" if value >= policy.brier_severe else "degraded"
                        if result["skill_exceeded"] or result["excess_exceeded"] else "healthy")
    return result
