"""Retraining policy and the candidate promotion gate requested by the agent."""

import re

import numpy as np

from src.data.features import training_arrays
from src.ml.training import score
from src.model import (DEFAULT_SPEC, load_artifact, load_incumbent, promote, save_candidate,
                       train_candidate)
from src.operations.agent import log
from src.operations.metrics import RETRAIN_ATTEMPTS, record_retrain_outcome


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
    if last is not None and new < policy.retrain_cooldown and not decision["severe"]:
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
    return log({**out, "outcome": outcome, "candidate": manifest["model_version"],
                "incumbent": incumbent and incumbent[1]["model_version"], "gate": gate})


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

    Both models are scored on the same matured validation rows that neither was trained
    on: dates at or after the candidate's validation start and the incumbent's training end.
    """
    x, y, dates = training_arrays(rows)
    floor = max(manifest["validation_start"], incumbent[1]["trained_through"]) \
        if incumbent else manifest["validation_start"]
    idx = [i for i, d in enumerate(dates) if d >= floor]
    checks = {"data_valid": all(r["close"] is not None for r in rows),
              "validation_rows": len(idx) >= policy.promotion_min_validation,
              "sha256": False, "api_contract": False,
              "brier_improvement": None, "auc_not_worse": None}
    gate = {"checks": checks, "comparison_rows": len(idx), "comparison_start": floor}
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
    from src.data.ingestion import load_offline
    from src.policy import Policy

    parser = argparse.ArgumentParser(description="Train and gate a first incumbent from offline data.")
    parser.add_argument("csv")
    parser.add_argument("root", type=Path)
    parser.add_argument("--through", help="last date (YYYY-MM-DD) of history to use")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    bars, rejected = load_offline(args.csv)
    if rejected:
        raise SystemExit(f"Refusing to train on {len(rejected)} rejected records")
    rows = build_dataset([b for b in bars if args.through is None or b["date"] <= args.through])
    result = handle_retraining({"retrain": True, "date": rows[-1]["date"], "triggers": ["BOOTSTRAP"],
                                "severe": False}, rows, {}, args.root, Policy.from_env())
    raise SystemExit(0 if result["outcome"] == "promoted" else 1)
