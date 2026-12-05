"""Chronological training, walk-forward model selection and one-shot test evaluation.

Rows are split 60/20/20 by time. Hyperparameters are chosen by expanding-window
walk-forward over the validation block only. The chosen settings are then refit
on train+validation and scored once on the untouched test block.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.features import FEATURES, training_arrays

SEED = 42
THRESHOLD = 0.5  # fixed: UP only if probability > 0.5; never tuned
TRAIN_FRACTION, VALIDATION_FRACTION = 0.6, 0.2  # test is the remaining 0.2
VALIDATION_FOLDS = 4
SELECTION_METRIC = "brier"  # lower is better
GRIDS = {
    "logistic_regression": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "random_forest": [{"n_estimators": 300, "max_depth": depth, "min_samples_leaf": leaf}
                      for depth in (3, 5, 8) for leaf in (10, 30)],
}


def make_model(name, params):
    """Logistic Regression scales inside its pipeline, so the scaler sees only fit() data."""
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **params))
    if name == "random_forest":
        # Single-threaded: parallel predict_proba sums trees in varying order (last-bit drift).
        return RandomForestClassifier(random_state=SEED, n_jobs=1, **params)
    raise ValueError(f"Unknown model {name}")


def score(y, probs):
    pred = (probs > THRESHOLD).astype(int)  # ties at 0.5 are DOWN
    return {
        "brier": float(brier_score_loss(y, probs)),
        "roc_auc": float(roc_auc_score(y, probs)) if len(set(y)) == 2 else None,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "rows": len(y),
    }


def matured(data, start):
    """Indices before `start` whose label (next close) was known by the first predicted session."""
    cutoff = data["dates"][start]
    return [i for i in range(start) if data["target_dates"][i] <= cutoff]


def fit_predict(name, params, data, start, stop):
    """Fit on matured rows before `start`, return the model and P(UP) for rows [start, stop)."""
    keep = matured(data, start)
    if len(set(data["y"][keep])) < 2:
        raise ValueError(f"Training window before {data['dates'][start]} has one class")
    model = make_model(name, params).fit(data["x"][keep], data["y"][keep])
    return model, model.predict_proba(data["x"][start:stop])[:, 1]


def walk_forward(name, params, data, train_end, val_end, folds):
    """Expanding window: each validation block is predicted by a model fit on everything before it."""
    edges = np.linspace(train_end, val_end, folds + 1).astype(int)
    probs = np.concatenate([fit_predict(name, params, data, a, b)[1]
                            for a, b in zip(edges, edges[1:])])
    return score(data["y"][train_end:val_end], probs)


def estimator_params(model):
    return (model[-1] if hasattr(model, "steps") else model).get_params()


def run(rows, grids=GRIDS, folds=VALIDATION_FOLDS):
    rows = sorted(rows, key=lambda r: r["date"])
    x, y, dates = training_arrays(rows)
    target_dates = {r["date"]: r["target_date"] for r in rows}
    data = {"x": x, "y": y, "dates": dates, "target_dates": [target_dates[d] for d in dates]}
    n = len(y)
    train_end, val_end = int(n * TRAIN_FRACTION), int(n * (TRAIN_FRACTION + VALIDATION_FRACTION))
    if val_end - train_end < folds or n - val_end < 1:
        raise ValueError(f"Not enough labeled rows ({n}) for the split")

    def block(a, b):
        return {"rows": b - a, "start": dates[a], "end": dates[b - 1]}

    report = {
        "features": list(FEATURES), "threshold": THRESHOLD, "seed": SEED,
        "selection_metric": SELECTION_METRIC, "validation_folds": folds,
        "split": {"train": block(0, train_end), "validation": block(train_end, val_end),
                  "test": block(val_end, n)},
        "models": {},
    }
    for name, grid in grids.items():
        trials = [{"params": p, "validation": walk_forward(name, p, data, train_end, val_end, folds)}
                  for p in grid]
        best = min(trials, key=lambda t: t["validation"][SELECTION_METRIC])
        # The only place test rows are touched: one fit on train+validation, one prediction.
        model, probs = fit_predict(name, best["params"], data, val_end, n)
        report["models"][name] = {
            "params": best["params"], "estimator_params": estimator_params(model),
            "validation": best["validation"], "test": score(y[val_end:], probs), "trials": trials,
        }
    report["selected"] = min(report["models"],
                             key=lambda m: report["models"][m]["validation"][SELECTION_METRIC])
    return report


def read_feature_rows(path):
    import csv
    text = {"date", "source", "target_date"}
    with open(path, newline="", encoding="utf-8") as file:
        return [{k: None if v == "" else v if k in text else float(v) for k, v in row.items()}
                for row in csv.DictReader(file)]


if __name__ == "__main__":
    import argparse
    import hashlib
    import json
    import os
    from pathlib import Path

    import mlflow

    parser = argparse.ArgumentParser(description="Train and evaluate NVDA direction models.")
    parser.add_argument("features_csv")
    parser.add_argument("report_json")
    args = parser.parse_args()

    report = run(read_feature_rows(args.features_csv))
    report["data_sha256"] = hashlib.sha256(Path(args.features_csv).read_bytes()).hexdigest()
    out = Path(args.report_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or Path("mlruns").resolve().as_uri())
    mlflow.set_experiment("nvda-direction")
    for name, result in report["models"].items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"model": name, "selected": str(name == report["selected"])})
            mlflow.log_params({**result["estimator_params"], "threshold": THRESHOLD, "seed": SEED,
                               "data_sha256": report["data_sha256"],
                               **{f"{part}_{k}": v for part, b in report["split"].items()
                                  for k, v in b.items()}})
            mlflow.log_metrics({f"{stage}_{k}": v for stage in ("validation", "test")
                                for k, v in result[stage].items() if v is not None})
            mlflow.log_dict(result, f"{name}.json")
    for name, result in report["models"].items():
        print(name, result["params"], "\n  validation", result["validation"], "\n  test      ", result["test"])
    print("selected on validation:", report["selected"])
