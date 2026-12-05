import csv
import hashlib
import json
import math
import os
import pickle
import tempfile
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.policy import (
    DRIFT_THRESHOLD,
    MAXIMUM_BASELINE_EXCESS,
    MAXIMUM_INCUMBENT_EXCESS,
    MIN_TRAIN,
    WINDOW,
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def iso_date(value):
    if date.fromisoformat(value).isoformat() != value:
        raise ValueError("Expected YYYY-MM-DD")
    return value


def validate(bars, as_of=None):
    if not isinstance(bars, list) or not bars:
        raise ValueError("Expected a nonempty bar array")
    previous = ""
    for bar in bars:
        try:
            day = iso_date(bar["date"])
            prices = [bar[k] for k in ("open", "high", "low", "close")]
            volume = bar["volume"]
            if (
                day <= previous
                or any(type(p) not in (int, float) or not math.isfinite(p) or p <= 0 for p in prices)
                or type(volume) is not int or volume < 0
            ):
                raise ValueError("Unordered dates, nonpositive prices or invalid volume")
            opening, high, low, close = prices
            if not low <= min(opening, close) <= max(opening, close) <= high:
                raise ValueError("Inconsistent OHLC")
        except (KeyError, TypeError, OverflowError, ValueError) as exc:
            raise ValueError(f"Invalid bar after {previous or 'start'}: {exc}") from exc
        previous = day
    if as_of is not None and previous != as_of:
        raise ValueError("Snapshot does not end at as_of")
    return bars


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if set(rows.fieldnames or []) != {"date", "open", "high", "low", "close", "volume"}:
            raise ValueError("Unexpected CSV header")
        bars = []
        for row in rows:
            try:
                volume = Decimal(row["volume"])
                if not volume.is_finite() or volume != volume.to_integral_value():
                    raise ValueError("Volume must be an integer")
                bars.append({"date": row["date"], "volume": int(volume),
                             **{key: float(row[key]) for key in ("open", "high", "low", "close")}})
            except (InvalidOperation, TypeError) as exc:
                raise ValueError("Invalid CSV number") from exc
    return validate(bars)


def features(bars):
    close = np.log([row["close"] for row in bars])
    volume = np.array([math.log1p(row["volume"]) for row in bars])
    result = []
    for i in range(10, len(bars)):
        row = bars[i]
        returns = np.diff(close[i-10:i+1])
        result.append([returns[-1], close[i]-close[i-5], returns.std(),
                       math.log(row["high"])-math.log(row["low"]),
                       math.log(row["close"])-math.log(row["open"]),
                       volume[i]-volume[i-10:i].mean()])
    return np.asarray(result).reshape(-1, 6)


def labeled(bars):
    x = features(bars)
    y = np.array([int(b["close"] > a["close"]) for a, b in zip(bars[10:], bars[11:])])
    return x[:-1], y


def estimator():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(file.name, path)


def current(root):
    manifest_path = root / "model-manifest.json"
    if not manifest_path.exists():
        return None, None
    manifest = json.loads(manifest_path.read_bytes())
    artifact = (root / manifest["model_path"]).read_bytes()
    if digest(artifact) != manifest["model_sha256"]:
        raise ValueError("Serving model hash mismatch")
    return pickle.loads(artifact), manifest


def train(root, bars, incumbent=None, revision=None):
    x, y = labeled(bars)
    holdout = max(15, len(y)//5)
    split = len(y)-holdout
    if split < MIN_TRAIN or len(set(y[:split])) < 2:
        raise ValueError("Insufficient labeled training history")
    val_start = bars[10+split]["date"]
    fit = estimator().fit(x[:split], y[:split])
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
    fit.fit(x, y)
    reference = x[-120:]
    data = canonical(bars)
    data_hash = digest(data)
    write_atomic(root / "training" / f"{data_hash}.json", data)
    blob = pickle.dumps({"pipeline": fit, "mean": reference.mean(axis=0),
                         "std": reference.std(axis=0).clip(.0001)})
    sha = digest(blob)
    model_path = f"models/{sha}.pkl"
    write_atomic(root / model_path, blob)
    tracking = os.getenv("MLFLOW_TRACKING_URI") or (root / "mlruns").resolve().as_uri()
    mlflow.set_tracking_uri(tracking)
    mlflow.set_experiment("nvda-direction")
    with mlflow.start_run() as run:
        manifest = {"model_path": model_path, "model_version": f"nvda-{sha[:16]}",
                    "model_sha256": sha, "trained_through": bars[-1]["date"],
                    "data_sha256": data_hash, "dvc_revision": revision,
                    "mlflow_run_id": run.info.run_id, "validation_metrics": metrics,
                    "quality_gate": gate, "passed": bool(passed), "validation_start": val_start}
        mlflow.log_params({"C": .1, "train_rows": split, "holdout_rows": holdout,
                           "data_sha256": data_hash, "trained_through": bars[-1]["date"],
                           "dvc_revision": revision or "unavailable"})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(root / model_path))
        mlflow.log_dict(manifest, "manifest.json")
    write_atomic(root / "candidates" / f"{manifest['mlflow_run_id']}.json", canonical(manifest))
    return manifest


def promote(root, manifest):
    if manifest["passed"]:
        write_atomic(root / "model-manifest.json", canonical(manifest))
        return True
    return False
