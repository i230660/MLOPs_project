"""Retraining policy and the candidate promotion gate requested by the agent."""

import logging
import os
import re
import time
from dataclasses import asdict

import numpy as np

from src.data.features import FEATURES, training_arrays
from src.ml.training import score
from src.model import (DEFAULT_SPEC, load_artifact, load_incumbent, promote, save_candidate,
                       train_candidate)
from src.operations.agent import log
from src.operations.metrics import RETRAIN_ATTEMPTS, record_retrain_outcome

logger = logging.getLogger(__name__)


def handle_retraining(decision, rows, state, root, policy, spec=DEFAULT_SPEC):
    """Act on a decision's retrain request. Mutates state['last_attempt_labelled_through'].

    Returns None when no retraining was requested, else an outcome record:
    skipped (insufficient labels or cooldown), failed, rejected or promoted.
    """
    if not decision["retrain"]:
        return None
    _, y, dates = training_arrays(rows)  # matured labels only
    out = {"event": "retraining", "date": decision["date"], "triggers": decision["triggers"],
           "severe": decision["severe"], "labelled": len(y)}
    if len(y) < policy.retrain_min_labelled:
        return log({**out, "outcome": "skipped", "reason": "INSUFFICIENT_LABELS"})
    last = state.get("last_attempt_labelled_through")
    new = len(y) if last is None else sum(d > last for d in dates)
    if last is not None and new < policy.retrain_cooldown and not (decision["severe"] or decision.get("new_alert")):
        return log({**out, "outcome": "skipped", "reason": "COOLDOWN", "new_matured": new})

    state["last_attempt_labelled_through"] = dates[-1]
    RETRAIN_ATTEMPTS.inc()
    incumbent = load_incumbent(root)
    try:
        manifest = save_candidate(root, train_candidate(rows, policy, spec))
    except Exception as exc:
        record_retrain_outcome("failed")
        return log({**out, "outcome": "failed", "reason": f"{type(exc).__name__}: {exc}"[:300],
                    "incumbent": incumbent and incumbent[1]["model_version"]})
    passed, gate = evaluate_candidate(root, manifest, incumbent, rows, policy)
    if passed:
        promote(root, manifest)
    outcome = "promoted" if passed else "rejected"
    record_retrain_outcome(outcome)
    result = {**out, "outcome": outcome, "candidate": manifest["model_version"],
              "candidate_sha256": manifest["model_sha256"],
              "incumbent": incumbent and incumbent[1]["model_version"], "gate": gate}
    result["mlflow_run_id"] = log_mlflow(root, manifest, result, policy)
    return log(result)


def log_mlflow(root, manifest, result, policy):
    """Record a promoted or rejected candidate as an MLflow run; never blocks retraining.

    Uses an explicit client (no process-global tracking URI or active run), so the
    training thread cannot interfere with anything else in the process.
    """
    try:
        from mlflow.entities import Metric, Param, RunTag
        from mlflow.tracking import MlflowClient

        client = MlflowClient(os.getenv("MLFLOW_TRACKING_URI") or (root / "mlruns").resolve().as_uri())
        experiment = client.get_experiment_by_name("nvda-direction")
        experiment_id = experiment.experiment_id if experiment else client.create_experiment("nvda-direction")
        run = client.create_run(experiment_id, run_name=f"{result['outcome']}-{manifest['model_version']}")
        run_id = run.info.run_id
        gate = result["gate"]
        params = {"features": ",".join(FEATURES), "model": manifest["spec"].get("name"),
                  **{f"model_{k}": v for k, v in manifest["spec"].get("params", {}).items()},
                  "trained_through": manifest["trained_through"],
                  "validation_start": manifest["validation_start"],
                  "data_sha256": manifest["data_sha256"], "model_sha256": manifest["model_sha256"],
                  **{f"policy_{k}": v for k, v in asdict(policy).items()}}
        metrics = {**{f"{who}_{k}": v for who in ("candidate", "incumbent")
                      for k, v in gate.get(who, {}).items() if v is not None},
                   **{f"gate_{k}": float(v) for k, v in gate["checks"].items() if v is not None}}
        tags = {"outcome": result["outcome"], "triggers": ",".join(result["triggers"]),
                "incumbent": str(result["incumbent"]), "model_version": manifest["model_version"]}
        stamp = int(time.time() * 1000)
        client.log_batch(run_id, metrics=[Metric(k, float(v), stamp, 0) for k, v in metrics.items()],
                         params=[Param(k, str(v)) for k, v in params.items()],
                         tags=[RunTag(k, v) for k, v in tags.items()])
        client.log_artifact(run_id, str(root / manifest["model_path"]), "model")
        client.log_dict(run_id, manifest, "manifest.json")
        client.set_terminated(run_id)
        return run_id
    except Exception as exc:  # a tracking-server outage must not stop the agent
        logger.warning("MLflow logging failed: %s", type(exc).__name__)
        return None


def contract_ok(model, x):
    """The prediction API contract: classes [0, 1] and finite probabilities summing to 1."""
    try:
        p = model.predict_proba(x)
        return bool(list(model.classes_) == [0, 1] and p.shape == (len(x), 2)
                    and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
                    and np.allclose(p.sum(axis=1), 1))
    except Exception:
        return False


def evaluate_candidate(root, manifest, incumbent, rows, policy):
    """Mandatory promotion checks. Every check must be True (None = not applicable).

    Both models are scored on the candidate's holdout: the most recent matured labels,
    which the candidate never trained on. An incumbent trained after the holdout began
    has seen some of those rows; that can only favour the incumbent (wrongful rejection,
    never wrongful promotion), and the count is recorded as incumbent_seen_rows.
    """
    x, y, dates = training_arrays(rows)
    idx = [i for i, d in enumerate(dates) if d >= manifest["validation_start"]]
    checks = {"data_valid": bool(np.isfinite(x).all() and set(y.tolist()) <= {0, 1}
                                 and all(a < b for a, b in zip(dates, dates[1:]))),
              "validation_rows": len(idx) >= policy.promotion_min_validation,
              "sha256": False, "api_contract": False,
              "brier_improvement": None, "auc_not_worse": None}
    gate = {"checks": checks, "comparison_rows": len(idx), "comparison_start": manifest["validation_start"],
            "incumbent_seen_rows": sum(dates[i] < incumbent[1]["trained_through"] for i in idx)
            if incumbent else 0,
            "criteria": {"min_validation_rows": policy.promotion_min_validation,
                         "min_relative_brier_improvement": policy.promotion_min_brier_improvement,
                         "max_auc_drop": policy.promotion_max_auc_drop}}
    if re.fullmatch(r"[0-9a-f]{64}", manifest["model_sha256"]):
        try:
            artifact = load_artifact(root, manifest)
            checks["sha256"] = True
        except (OSError, ValueError):
            artifact = None
    else:
        artifact = None
    if artifact is not None:
        checks["api_contract"] = contract_ok(artifact["model"], x[-max(len(idx), 1):])

    if checks["validation_rows"] and checks["api_contract"]:
        cand = score(y[idx], artifact["model"].predict_proba(x[idx])[:, 1])
        gate["candidate"] = cand
        if incumbent:
            inc = score(y[idx], incumbent[0]["model"].predict_proba(x[idx])[:, 1])
            gate["incumbent"] = inc
            checks["brier_improvement"] = cand["brier"] <= inc["brier"] * (
                1 - policy.promotion_min_brier_improvement)
            checks["auc_not_worse"] = (cand["roc_auc"] is not None and inc["roc_auc"] is not None
                                       and cand["roc_auc"] >= inc["roc_auc"] - policy.promotion_max_auc_drop)
    elif incumbent:
        checks["brier_improvement"] = checks["auc_not_worse"] = False  # cannot be verified
    passed = all(v is not False for v in checks.values())
    return passed, gate


if __name__ == "__main__":
    import argparse
    import logging
    from pathlib import Path

    from src.data.features import build_dataset
    from src.data.ingestion import clean, load_offline
    from src.operations.store import Store
    from src.policy import Policy

    parser = argparse.ArgumentParser(description="Train and gate a model from the development CSV "
                                     "or, during replay, from the bar store (state.sqlite3).")
    parser.add_argument("csv", help="development CSV, or the replay state.sqlite3")
    parser.add_argument("root", type=Path)
    parser.add_argument("--through", help="last date (YYYY-MM-DD) of history to use")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.csv.endswith(".sqlite3"):  # currently visible replay data, quarantined rows as gaps
        bars, rejected = clean(Store(args.csv).bar_records(args.through), "store")
    else:
        bars, rejected = load_offline(args.csv)
        if rejected:
            raise SystemExit(f"Refusing to train on {len(rejected)} rejected records")
    rows = build_dataset([b for b in bars if args.through is None or b["date"] <= args.through])
    result = handle_retraining({"retrain": True, "date": rows[-1]["date"], "triggers": ["BOOTSTRAP"],
                                "severe": False}, rows, {}, args.root, Policy())
    raise SystemExit(0 if result["outcome"] == "promoted" else 1)
