"""Null calibration of PSI thresholds.

Simulates "nothing has changed": a reference window and a run of daily monitoring
windows are both drawn by moving-block bootstrap from the same pre-deployment
feature rows. The max-over-features PSI those windows produce is pure sampling
noise, so its percentiles say how high PSI gets without drift. Blocks keep the
short-range autocorrelation of rolling features (a 20-day volatility today is
almost the same tomorrow).
"""

import numpy as np

from src.data.features import FEATURES
from src.ml.drift import complete_rows


def null_paths(pool, policy, sims=2000, days=300, block=20, seed=0):
    """(sims, days) array of max-over-features PSI on stationary bootstrap paths.

    Uses the same quantile edges and additive smoothing as src.ml.drift.
    """
    rng = np.random.default_rng(seed)
    n_ref, n_mon, s = policy.psi_reference_rows, policy.psi_monitor_rows, policy.psi_smoothing
    inner = np.linspace(0, 1, policy.psi_bins + 1)[1:-1]

    def sample(n):
        starts = rng.integers(0, len(pool) - block + 1, -(-n // block))
        return np.concatenate([pool[i:i + block] for i in starts])[:n]

    paths = np.empty((sims, days))
    for k in range(sims):
        ref, series = sample(n_ref), sample(n_mon + days - 1)
        per_feature = []
        for f in range(pool.shape[1]):
            edges = np.unique(np.quantile(ref[:, f], inner))
            bins = len(edges) + 1
            expected = (np.bincount(np.searchsorted(edges, ref[:, f], "right"), minlength=bins) + s) \
                / (n_ref + s * bins)
            onehot = np.eye(bins)[np.searchsorted(edges, series[:, f], "right")]
            cum = np.vstack([np.zeros(bins), np.cumsum(onehot, axis=0)])
            actual = (cum[n_mon:] - cum[:-n_mon] + s) / (n_mon + s * bins)  # each sliding window
            per_feature.append(((actual - expected) * np.log(actual / expected)).sum(axis=1))
        paths[k] = np.max(per_feature, axis=0)
    return paths


def path_trigger_rate(paths, threshold, consecutive):
    """Share of paths with `consecutive` checks in a row at or above threshold."""
    hits = paths >= threshold
    run = hits[:, consecutive - 1:].copy()
    for lag in range(1, consecutive):
        run &= hits[:, consecutive - 1 - lag:hits.shape[1] - lag]
    return float(run.any(axis=1).mean())


def calibrate(rows, policy, sims=2000, days=300, block=20, seed=0):
    pool = np.array([[r[f] for f in FEATURES] for r in complete_rows(rows)])
    paths = null_paths(pool, policy, sims, days, block, seed)
    q = {p: float(np.quantile(paths, p / 100)) for p in (50, 95, 99, 99.9)}
    thresholds = {"warning": round(q[95], 3), "retrain": round(q[99], 3), "severe": round(q[99.9], 3)}
    return {
        "pool_rows": len(pool), "pool_start": complete_rows(rows)[0]["date"],
        "pool_end": complete_rows(rows)[-1]["date"], "sims": sims, "days": days, "block": block,
        "seed": seed, "bins": policy.psi_bins, "reference_rows": policy.psi_reference_rows,
        "monitor_rows": policy.psi_monitor_rows, "percentiles": q, "thresholds": thresholds,
        "path_trigger_rate": {f"{name}_x{c}": path_trigger_rate(paths, t, c)
                              for name, t in thresholds.items() for c in (1, 2)},
    }


if __name__ == "__main__":
    import argparse
    import json

    from src.data.features import build_dataset
    from src.data.ingestion import load_offline
    from src.policy import Policy

    parser = argparse.ArgumentParser(description="Calibrate PSI thresholds on pre-deployment data.")
    parser.add_argument("csv")
    parser.add_argument("--before", required=True, help="first date NOT used (YYYY-MM-DD)")
    parser.add_argument("--sims", type=int, default=2000)
    parser.add_argument("--block", type=int, default=20)
    args = parser.parse_args()
    bars, rejected = load_offline(args.csv)
    rows = build_dataset([b for b in bars if b["date"] < args.before])
    print(json.dumps(calibrate(rows, Policy(), sims=args.sims, block=args.block), indent=2))
