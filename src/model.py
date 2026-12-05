import hashlib
import json
import os
import pickle
import tempfile

import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Keep existing imports from src.model available to callers.
from src.data.features import features, labeled
from src.data.ingestion import iso_date, read_csv, validate
from src.ml.evaluation import evaluate_candidate
from src.policy import (
    DRIFT_THRESHOLD,
    MIN_TRAIN,
    WINDOW,
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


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
    metrics, gate, passed = evaluate_candidate(fit, x, y, split, val_start, incumbent)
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
