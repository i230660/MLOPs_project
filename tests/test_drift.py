import copy
import json
import math

import numpy as np
import pytest
from scipy.stats import norm

from src.data.features import FEATURES
from src.ml.calibration import block_length
from src.ml.drift import assess_psi, baseline_probabilities, fit_reference, psi, rolling_brier
from src.policy import Policy

POLICY = Policy(psi_monitor_rows=100, psi_bins=10, psi_warning=.10,
                psi_retrain=.20, psi_severe=.30)


def quantile_sample(n, shift=0.0):
    """Evenly spaced N(shift, 1) quantiles: a noise-free synthetic distribution."""
    return norm.ppf((np.arange(n) + 0.5) / n) + shift


def feature_rows(start, n, shift=0.0, only=None):
    values = quantile_sample(n)
    rows = []
    for i in range(n):
        row = {"date": f"d{start + i:05d}", "target": None}
        row.update({f: values[i] + (shift if only in (None, f) else 0) for f in FEATURES})
        rows.append(row)
    return rows


REFERENCE_ROWS = feature_rows(0, 750)


@pytest.fixture(scope="module")
def reference():
    return fit_reference(REFERENCE_ROWS, 0.24, POLICY)


@pytest.mark.parametrize(("shift", "status", "low", "high"), [
    (0.0, "normal", 0.0, 0.10),
    (0.4, "warning", 0.10, 0.20),
    (0.5, "retrain", 0.20, 0.30),
    (1.0, "severe", 0.30, math.inf),
])
def test_psi_levels_on_shifted_distributions(reference, shift, status, low, high):
    result = assess_psi(REFERENCE_ROWS + feature_rows(750, 100, shift), reference, POLICY)
    assert low <= result["max"] < high
    assert result["status"] == status
    assert result["rows"] == 100 and result["start"] == "d00750"


def test_psi_is_per_feature_and_max_drives_status(reference):
    result = assess_psi(feature_rows(750, 100, 1.0, only="rsi_14"), reference, POLICY)
    assert result["feature"] == "rsi_14" and result["status"] == "severe"
    assert all(v < 0.10 for f, v in result["by_feature"].items() if f != "rsi_14")


def test_psi_formula_and_empty_bin_smoothing(reference):
    assert psi([0.5, 0.5], [0.25, 0.75]) == pytest.approx(
        (0.25 - 0.5) * math.log(0.25 / 0.5) + (0.75 - 0.5) * math.log(0.75 / 0.5))
    far = assess_psi(feature_rows(750, 100, 50.0), reference, POLICY)  # all in the top bin
    assert math.isfinite(far["max"]) and far["status"] == "severe"


def test_reference_is_frozen_and_reused(reference):
    frozen = copy.deepcopy(reference)
    edges = reference["features"]["ret_1d"]["edges"]
    assert len(edges) == POLICY.psi_bins - 1
    assert reference["rows"] == 750 and reference["start"] == "d00000"
    assess_psi(feature_rows(750, 100, 1.0), reference, POLICY)
    assert reference == frozen
    with pytest.raises(ValueError, match="750"):
        fit_reference(REFERENCE_ROWS[:749], 0.24, POLICY)


def test_psi_needs_full_monitoring_window(reference):
    assert assess_psi(feature_rows(750, 99), reference, POLICY) is None


def labelled_rows(n):
    """Rows whose target alternates 1, 0, ...; the last row is not yet matured.
    Row i's label is observable at the next session, d{i+1}."""
    return [{"date": f"d{i:05d}", "target": None if i == n - 1 else (i + 1) % 2,
             "target_date": None if i == n - 1 else f"d{i + 1:05d}"} for i in range(n)]


def predictions(rows, right, wrong):
    """Predict `right` probability on the true class, i.e. Brier = (1 - right)^2."""
    return [{"date": r["date"], "probability_up": right if r["target"] else wrong}
            for r in rows if r["target"] is not None]


@pytest.mark.parametrize(("right", "status"), [
    (0.70, "healthy"),   # 0.09, far better than the 0.25 base-rate forecast
    (0.50, "healthy"),   # 0.25, the same as the base-rate forecast: no skill, but no loss
    (0.48, "degraded"),  # 0.2704, consistently worse than the base-rate forecast
    (0.40, "severe"),    # 0.36
])
def test_rolling_brier_levels(right, status):
    rows = labelled_rows(80)
    result = rolling_brier(predictions(rows, right, 1 - right), rows, POLICY)
    assert result["value"] == pytest.approx((1 - right) ** 2)
    assert result["status"] == status
    assert (result["matured"], result["window"]) == (79, 50)


def test_brier_uses_only_matured_predictions_and_latest_window():
    rows = labelled_rows(60)
    preds = predictions(rows, 0.9, 0.1)[:-50] + predictions(rows, 0.5, 0.5)[-50:]
    preds += [{"date": rows[-1]["date"], "probability_up": 1.0},   # label not yet known
              {"date": "d99999", "probability_up": 1.0}]           # session not in data
    result = rolling_brier(preds, rows, POLICY)
    assert result["matured"] == 59 and result["value"] == pytest.approx(0.25)


def test_brier_waits_for_minimum_predictions():
    rows = labelled_rows(50)  # 49 matured
    result = rolling_brier(predictions(rows, 0.9, 0.1), rows, POLICY)
    assert result["value"] is None and result["status"] == "insufficient"


def test_brier_excess_over_reference():
    rows = labelled_rows(80)
    healthy = rolling_brier(predictions(rows, 0.55, 0.45), rows, POLICY, reference_brier=0.15)
    assert healthy["status"] == "degraded" and healthy["excess_exceeded"]  # 0.2025 - 0.15
    assert not healthy["skill_exceeded"]                                  # still beats base rate
    edge = rolling_brier(predictions(rows, 0.5, 0.5), rows, POLICY, reference_brier=0.20)
    assert edge["excess"] == 0.05 and edge["excess_exceeded"]              # inclusive
    fine = rolling_brier(predictions(rows, 0.55, 0.45), rows, POLICY, reference_brier=0.16)
    assert not fine["excess_exceeded"]


def test_baseline_is_causal_and_uses_the_latest_60_labels():
    rows = [{"date": f"d{i:03d}", "target": int(i >= 100), "target_date": f"d{i + 1:03d}"}
            for i in range(200)]
    base = baseline_probabilities(rows, ["d000", "d050", "d101", "d130", "d170"], 60)
    assert base["d000"] is None                    # nothing observable yet
    assert base["d050"] == 0.05                    # all DOWN so far, clipped
    assert base["d101"] == pytest.approx(0.05)     # the first UP label is seen at d101: 1/60
    assert base["d130"] == pytest.approx(30 / 60)  # labels 70..129, never later ones
    assert base["d170"] == 0.95                    # 60 of 60 UP, clipped


def test_brier_skill_needs_a_significant_paired_gap():
    rows = labelled_rows(80)
    worse = rolling_brier(predictions(rows, 0.48, 0.52), rows, POLICY)
    assert worse["skill_gap"] > worse["skill_limit"] and worse["skill_exceeded"]
    assert json.loads(json.dumps(worse, allow_nan=False)) == worse  # recorded as evidence: plain JSON types
    noisy = rolling_brier([{"date": r["date"], "probability_up": 0.7 if i % 4 < 2 else 0.3}
                           for i, r in enumerate(rows) if r["target"] is not None], rows, POLICY)
    assert noisy["value"] == pytest.approx(0.29, abs=0.01)  # confident, right only half the time
    assert 0 < noisy["skill_gap"] < noisy["skill_limit"]  # worse on average, not significantly


def test_block_length_follows_persistence():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=1000)
    persistent = np.zeros(1000)
    for t in range(1, 1000):
        persistent[t] = 0.95 * persistent[t - 1] + noise[t]
    assert block_length(noise) < 3 < 15 < block_length(persistent)


def test_policy_thresholds_are_configurable():
    policy = Policy.from_env({"POLICY_PSI_SEVERE": "2.0", "POLICY_BRIER_WINDOW": "30"})
    assert (policy.psi_severe, policy.brier_window) == (2.0, 30)
    with pytest.raises(ValueError, match="PSI thresholds"):
        Policy(psi_retrain=0.4)
    with pytest.raises(ValueError, match="POLICY_BRIER_WINDOW must be int"):
        Policy.from_env({"POLICY_BRIER_WINDOW": "1.5"})
