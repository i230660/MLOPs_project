import json
import logging
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
from prometheus_client import REGISTRY

from src.data.features import build_dataset
from src.data.ingestion import load_replay
from src.ml.drift import fit_reference
from src.model import load_incumbent, promote, save_candidate
from src.operations import retraining
from src.operations.agent import decide
from src.policy import Policy

# Small reference window so synthetic snapshots stay short; PSI thresholds parked out of
# reach unless a test is about PSI.
POLICY = Policy(psi_reference_rows=200, psi_monitor_rows=50,
                psi_warning=50, psi_retrain=50, psi_severe=50)
SPEC = {"name": "random_forest", "params": {"n_estimators": 30, "max_depth": 3, "min_samples_leaf": 20}}


def market(n=400, seed=0, shock_from=None):
    """Mean-reverting returns (learnable signal); optional 10x volatility shock at the end."""
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = -0.5 * r[t - 1] + rng.normal(0, 0.01 * (10 if shock_from and t >= shock_from else 1))
    close = 100 * np.exp(np.cumsum(r))
    return [{"date": (date(2020, 1, 1) + timedelta(days=i)).isoformat(), "open": c,
             "high": c * 1.01, "low": c * 0.99, "close": c, "volume": int(v)}
            for i, (c, v) in enumerate(zip(close, rng.integers(1_000, 5_000, n)))]


def rows_of(records):
    return build_dataset(load_replay(records, "t")[0])


class Constant:
    classes_ = np.array([0, 1])

    def __init__(self, p):
        self.p = p

    def predict_proba(self, x):
        return np.column_stack([np.full(len(x), 1 - self.p), np.full(len(x), self.p)])


def install(root, rows, model, through=None, validation_brier=0.24, policy=POLICY):
    """Save and promote a stub incumbent trained 'through' a date."""
    seen = [r for r in rows if through is None or r["date"] <= through]
    manifest = save_candidate(root, {
        "spec": {"name": "stub"}, "model": model, "trained_through": seen[-1]["date"],
        "validation_start": seen[-1]["date"], "validation_metrics": {}, "data_sha256": "0" * 64,
        "reference": fit_reference(seen, validation_brier, policy)})
    promote(root, manifest)
    return load_incumbent(root)


def history(rows, incumbent, right):
    """Matured PREDICTED decisions with probability `right` on the true class."""
    version = incumbent[1]["model_version"]
    return [{"status": "PREDICTED", "model_version": version, "date": r["date"],
             "probability_up": right if r["target"] else 1 - right}
            for r in rows if r["target"] is not None]


@pytest.fixture
def records():
    return market()


@pytest.fixture
def incumbent(tmp_path, records):
    return install(tmp_path, rows_of(records), Constant(0.6))


# --- decision branches -------------------------------------------------------------

@pytest.mark.parametrize("corrupt", [
    lambda r: r[-1].update(low=r[-1]["high"] * 2),   # the as_of bar itself
    lambda r: r[-15].update(close=None),             # inside the latest feature window
    lambda r: r.append(dict(r[-1])),                 # duplicate as_of
    lambda r: [r[i].update(volume=-1) for i in range(-50, -21, 2)],  # 15 of last 50 invalid
])
def test_invalid_data_abstains(records, incumbent, corrupt):
    corrupt(records)
    decision, rows = decide(records, incumbent, [], POLICY)
    assert (decision["status"], decision["reason_code"], rows) == ("ABSTAINED", "INVALID_DATA", None)
    assert decide("not a list", incumbent, [], POLICY)[0]["reason_code"] == "INVALID_DATA"


@pytest.mark.parametrize("corrupt", [
    lambda r: r[100].update(close=""),               # old history
    lambda r: r[5].update(low=r[5]["high"] * 2),
    lambda r: r.append(dict(r[50])),                 # old duplicate date
    lambda r: r.insert(3, {"date": "not-a-date", "close": 1}),
])
def test_old_bad_rows_are_quarantined_not_fatal(records, incumbent, corrupt):
    corrupt(records)
    decision, rows = decide(records, incumbent, [], POLICY)
    assert decision["status"] == "PREDICTED" and decision["quarantined"]["count"] >= 1
    assert rows is not None and not any(r["close"] is None and r["target"] is not None for r in rows)


def test_snapshot_must_end_at_event_as_of(records, incumbent):
    assert decide(records, incumbent, [], POLICY, as_of=records[-1]["date"])[0]["status"] == "PREDICTED"
    decision, _ = decide(records[:-1], incumbent, [], POLICY, as_of=records[-1]["date"])
    assert decision["reason_code"] == "INVALID_DATA"


def test_insufficient_history_abstains(records, incumbent):
    assert decide(records[:15], incumbent, [], POLICY)[0]["reason_code"] == "INSUFFICIENT_DATA"
    assert decide(records[:60], incumbent, [], POLICY)[0]["reason_code"] == "INSUFFICIENT_DATA"


def test_missing_or_corrupt_model_abstains(tmp_path, records, incumbent):
    assert decide(records, None, [], POLICY)[0]["reason_code"] == "MODEL_UNAVAILABLE"
    (tmp_path / incumbent[1]["model_path"]).write_bytes(b"tampered")
    assert load_incumbent(tmp_path) is None
    broken = ({**incumbent[0], "model": Constant(float("nan"))}, incumbent[1])
    assert decide(records, broken, [], POLICY)[0]["reason_code"] == "MODEL_UNAVAILABLE"


def test_severe_psi_abstains_and_triggers_retraining(tmp_path):
    records = market(shock_from=340)
    rows = rows_of(records)
    incumbent = install(tmp_path, rows, Constant(0.6), through=rows[339]["date"])
    policy = replace(POLICY, psi_warning=0.10, psi_retrain=0.20, psi_severe=0.30)
    decision, _ = decide(records, incumbent, [], policy)
    assert (decision["reason_code"], decision["severe"], decision["retrain"]) == ("DRIFT_UNSAFE", True, True)
    assert "PSI_SEVERE" in decision["triggers"] and decision["psi"]["max"] >= 0.30
    assert decision["psi"]["feature"] in ("vol_5", "vol_20", "ret_1d", "ret_5d", "ret_10d")


def test_severe_brier_abstains_and_triggers_retraining(records, incumbent):
    decision, _ = decide(records, incumbent, history(rows_of(records), incumbent, 0.4), POLICY)
    assert decision["reason_code"] == "DRIFT_UNSAFE"
    assert decision["triggers"] == ["BRIER_SEVERE", "BRIER_SKILL", "BRIER_EXCESS"]
    assert decision["brier"]["value"] == pytest.approx(0.36)


def test_psi_retrain_still_predicts(records, incumbent):
    policy = replace(POLICY, psi_warning=0, psi_retrain=0)
    decision, _ = decide(records, incumbent, [], policy)
    assert decision["status"] == "PREDICTED" and decision["triggers"] == ["PSI_RETRAIN"]
    assert decision["retrain"] and not decision["severe"]


def test_no_skill_model_at_coin_flip_brier_does_not_trigger(records, incumbent):
    # Brier 0.25 is what the base-rate forecast scores too: noise, not drift.
    decision, _ = decide(records, incumbent, history(rows_of(records), incumbent, 0.5), POLICY)
    assert decision["status"] == "PREDICTED" and decision["triggers"] == []
    assert decision["brier"]["value"] == pytest.approx(0.25) and not decision["brier"]["skill_exceeded"]


def test_brier_skill_loss_still_predicts(records, incumbent):
    decision, _ = decide(records, incumbent, history(rows_of(records), incumbent, 0.47), POLICY)
    brier = decision["brier"]
    assert decision["status"] == "PREDICTED" and decision["triggers"] == ["BRIER_SKILL"]
    assert brier["value"] == pytest.approx(0.2809) and brier["skill_gap"] > brier["skill_limit"] > 0
    assert brier["baseline"] < brier["value"] and brier["status"] == "degraded"


def test_brier_excess_over_reference_triggers_retraining(tmp_path, records):
    rows = rows_of(records)
    incumbent = install(tmp_path, rows, Constant(0.6), validation_brier=0.15)
    decision, _ = decide(records, incumbent, history(rows, incumbent, 0.55), POLICY)
    assert decision["status"] == "PREDICTED" and decision["triggers"] == ["BRIER_EXCESS"]
    assert decision["brier"]["status"] == "degraded"


def test_healthy_snapshot_predicts_with_incumbent(records, incumbent, caplog):
    other = [{**d, "model_version": "nvda-old"} for d in history(rows_of(records), incumbent, 0.4)]
    with caplog.at_level(logging.INFO, logger="src.operations.agent"):
        decision, _ = decide(records, incumbent, other, POLICY)  # old model's errors ignored
    assert (decision["status"], decision["direction"], decision["probability_up"]) == ("PREDICTED", "UP", 0.6)
    assert decision["triggers"] == [] and decision["brier"]["status"] == "insufficient"
    assert json.loads(caplog.records[-1].getMessage())["status"] == "PREDICTED"
    tie = (incumbent[0] | {"model": Constant(0.5)}, incumbent[1])
    assert decide(records, tie, [], POLICY)[0]["direction"] == "DOWN"


def test_decisions_are_deterministic(records, incumbent):
    past = history(rows_of(records), incumbent, 0.55)
    assert decide(records, incumbent, past, POLICY) == decide(records, incumbent, past, POLICY)


# --- retraining and promotion --------------------------------------------------------

def request(rows, severe=False):
    return {"retrain": True, "date": rows[-1]["date"], "triggers": ["TEST"], "severe": severe}


def outcome_count(outcome):
    return REGISTRY.get_sample_value("nvda_model_retrains_total", {"outcome": outcome}) or 0


def test_no_request_means_no_retraining(tmp_path, records):
    assert retraining.handle_retraining({"retrain": False}, rows_of(records), {}, tmp_path, POLICY) is None


def test_retraining_needs_enough_matured_labels(tmp_path, records):
    rows = rows_of(records[:110])  # 89 labelled
    result = retraining.handle_retraining(request(rows), rows, {}, tmp_path, POLICY, SPEC)
    assert (result["outcome"], result["reason"]) == ("skipped", "INSUFFICIENT_LABELS")


def test_cooldown_unless_severe(tmp_path, records, incumbent):
    rows = rows_of(records)
    state = {"last_attempt_labelled_through": rows[-10]["date"]}  # 8 new matured labels
    result = retraining.handle_retraining(request(rows), rows, state, tmp_path, POLICY, SPEC)
    assert (result["outcome"], result["reason"], result["new_matured"]) == ("skipped", "COOLDOWN", 8)
    result = retraining.handle_retraining(request(rows, severe=True), rows, state, tmp_path, POLICY, SPEC)
    assert result["outcome"] in ("promoted", "rejected")
    assert state["last_attempt_labelled_through"] == rows[-2]["date"]


def test_retraining_failure_keeps_incumbent(tmp_path, records, incumbent, monkeypatch):
    def boom(*args):
        raise RuntimeError("trainer crashed")
    monkeypatch.setattr(retraining, "train_candidate", boom)
    before = outcome_count("failed")
    rows = rows_of(records)
    result = retraining.handle_retraining(request(rows), rows, {}, tmp_path, POLICY, SPEC)
    assert result["outcome"] == "failed" and "trainer crashed" in result["reason"]
    assert outcome_count("failed") == before + 1
    assert load_incumbent(tmp_path)[1] == incumbent[1]


def test_candidate_rejected_when_not_better(tmp_path, records, incumbent):
    rows = rows_of(records)
    strict = replace(POLICY, promotion_min_brier_improvement=1.0)  # demands a perfect model
    result = retraining.handle_retraining(request(rows), rows, {}, tmp_path, strict, SPEC)
    assert result["outcome"] == "rejected"
    assert result["gate"]["checks"]["brier_improvement"] is False
    assert load_incumbent(tmp_path)[1] == incumbent[1]
    kept = [json.loads(p.read_text()) for p in (tmp_path / "candidates").glob("*.json")]
    assert result["candidate"] in [m["model_version"] for m in kept]  # kept for audit, not served


def test_recent_incumbent_is_compared_on_the_same_holdout(tmp_path, records):
    """A recently trained incumbent is still scored on the candidate's 100-row holdout,
    and the rows it may have trained on are counted, not hidden."""
    rows = rows_of(records)
    install(tmp_path, rows, Constant(0.5), through=rows[-40]["date"])
    result = retraining.handle_retraining(request(rows), rows, {}, tmp_path, POLICY, SPEC)
    gate = result["gate"]
    assert gate["comparison_rows"] == POLICY.holdout_rows and gate["checks"]["validation_rows"]
    assert 0 < gate["incumbent_seen_rows"] < POLICY.holdout_rows
    assert result["outcome"] in ("promoted", "rejected") and "incumbent" in gate


def test_candidate_without_enough_holdout_is_rejected(tmp_path, records):
    rows = rows_of(records)
    incumbent = install(tmp_path, rows, Constant(0.5))
    short = replace(POLICY, holdout_rows=50)  # promotion still demands 100 validation rows
    manifest = retraining.save_candidate(tmp_path, retraining.train_candidate(rows, short, SPEC)
                                         | {"validation_start": rows[-40]["date"]})
    passed, gate = retraining.evaluate_candidate(tmp_path, manifest, incumbent, rows, POLICY)
    assert not passed and gate["checks"]["validation_rows"] is False
    assert load_incumbent(tmp_path)[1] == incumbent[1]


def test_retraining_run_is_logged_to_mlflow(tmp_path, records):
    from mlflow.tracking import MlflowClient

    rows = rows_of(records)
    install(tmp_path, rows, Constant(0.5), through=rows[230]["date"])
    result = retraining.handle_retraining(request(rows), rows, {}, tmp_path, POLICY, SPEC)
    run = MlflowClient((tmp_path / "mlruns").resolve().as_uri()).get_run(result["mlflow_run_id"])
    assert run.data.tags["outcome"] == result["outcome"]
    assert run.data.params["trained_through"] == rows[-1]["date"]
    assert run.data.params["policy_psi_retrain"] == str(POLICY.psi_retrain)
    assert "candidate_brier" in run.data.metrics and "gate_sha256" in run.data.metrics


def test_better_candidate_is_promoted(tmp_path, records):
    rows = rows_of(records)
    install(tmp_path, rows, Constant(0.5), through=rows[230]["date"])  # uninformative incumbent
    before = outcome_count("promoted")
    result = retraining.handle_retraining(request(rows), rows, {}, tmp_path, POLICY, SPEC)
    gate = result["gate"]
    assert result["outcome"] == "promoted", gate
    assert all(gate["checks"].values())
    assert gate["candidate"]["brier"] <= gate["incumbent"]["brier"] * 0.98
    assert load_incumbent(tmp_path)[1]["model_version"] == result["candidate"]
    assert outcome_count("promoted") == before + 1


def test_gate_rejects_bad_hash_and_broken_contract(tmp_path, records):
    rows = rows_of(records)
    manifest = save_candidate(tmp_path, {
        "spec": {}, "model": Constant(float("nan")), "trained_through": rows[-1]["date"],
        "validation_start": rows[150]["date"], "validation_metrics": {}, "data_sha256": "0" * 64,
        "reference": fit_reference(rows, 0.25, POLICY)})
    passed, gate = retraining.evaluate_candidate(tmp_path, manifest, None, rows, POLICY)
    assert not passed and gate["checks"]["sha256"] and gate["checks"]["api_contract"] is False
    (tmp_path / manifest["model_path"]).write_bytes(b"tampered")
    passed, gate = retraining.evaluate_candidate(tmp_path, manifest, None, rows, POLICY)
    assert not passed and gate["checks"]["sha256"] is False
