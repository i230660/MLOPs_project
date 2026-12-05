"""Candidate training, content-addressed artifacts and the serving manifest."""

import hashlib
import json
import logging
import os
import pickle
import tempfile

from src.data.features import training_arrays
from src.ml.drift import fit_reference
from src.ml.training import fit_predict, score

logger = logging.getLogger(__name__)

# Frozen from the offline selection report; retraining refits it, it does not re-tune.
DEFAULT_SPEC = {"name": "random_forest",
                "params": {"n_estimators": 300, "max_depth": 3, "min_samples_leaf": 30}}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(file.name, path)


def train_candidate(rows, policy, spec=DEFAULT_SPEC):
    """Fit on matured labels before a chronological holdout and score on that holdout."""
    x, y, dates = training_arrays(rows)
    if len(y) < policy.retrain_min_labelled:
        raise ValueError(f"Need {policy.retrain_min_labelled} labelled rows, found {len(y)}")
    holdout = max(policy.promotion_min_validation, int(len(y) * policy.validation_fraction))
    split = len(y) - holdout
    if split < 2:
        raise ValueError(f"No training rows left before a {holdout}-row validation holdout")
    target = {r["date"]: r["target_date"] for r in rows}
    data = {"x": x, "y": y, "dates": dates, "target_dates": [target[d] for d in dates]}
    model, probs = fit_predict(spec["name"], spec["params"], data, split, len(y))
    metrics = score(y[split:], probs)
    return {"spec": spec, "model": model, "trained_through": rows[-1]["date"],
            "validation_start": dates[split], "validation_metrics": metrics,
            "reference": fit_reference(rows, metrics["brier"], policy),
            "data_sha256": digest(canonical(rows))}


def save_candidate(root, candidate):
    """Write the artifact under its SHA-256 and return its manifest. Does not promote."""
    blob = pickle.dumps({k: candidate[k] for k in ("model", "spec", "reference")})
    sha = digest(blob)
    manifest = {"model_path": f"models/{sha}.pkl", "model_version": f"nvda-{sha[:16]}",
                "model_sha256": sha, **{k: candidate[k] for k in (
                    "spec", "trained_through", "validation_start", "validation_metrics",
                    "data_sha256")},
                "reference_window": {k: candidate["reference"][k] for k in ("start", "end", "rows")}}
    write_atomic(root / manifest["model_path"], blob)
    write_atomic(root / "candidates" / f"{sha}.json", canonical(manifest))
    return manifest


def load_artifact(root, manifest):
    """Unpickle only an artifact whose bytes match the manifest hash."""
    blob = (root / manifest["model_path"]).read_bytes()
    if digest(blob) != manifest["model_sha256"]:
        raise ValueError("Model artifact hash mismatch")
    return pickle.loads(blob)


def current(root):
    path = root / "model-manifest.json"
    if not path.exists():
        return None, None
    manifest = json.loads(path.read_bytes())
    return load_artifact(root, manifest), manifest


def load_incumbent(root):
    """(artifact, manifest) of the serving model, or None if missing or unusable."""
    try:
        artifact, manifest = current(root)
    except Exception as exc:  # corrupt manifest, missing file, hash mismatch, bad pickle
        logger.warning("Incumbent unusable: %s", type(exc).__name__)
        return None
    return None if artifact is None else (artifact, manifest)


def promote(root, manifest):
    """Point serving at this manifest. Call only after the promotion gate passes."""
    write_atomic(root / "model-manifest.json", canonical(manifest))
