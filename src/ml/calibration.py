"""Null calibration of PSI thresholds.

Simulates "nothing has changed": a reference window and a run of daily monitoring
windows are both drawn by moving-block bootstrap from the same pre-deployment
feature rows. The max-over-features PSI those windows produce is pure sampling
noise, so its percentiles say how high PSI gets without drift. Blocks keep the
autocorrelation of rolling features (a 20-day volatility today is almost the same
tomorrow). The block length is not a free choice: it is the Politis-White automatic
length of the most persistent feature in the pool.
"""

import math

import numpy as np

from src.data.features import FEATURES
from src.ml.drift import complete_rows


def block_length(x):
    """Politis-White (2004; Patton-Politis-White 2009) automatic block length for a
    circular/moving-block bootstrap of one series, capped at min(3*sqrt(n), n/3)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    x = x - x.mean()
    kn = max(5, math.ceil(math.log10(n)))
    mmax = math.ceil(math.sqrt(n)) + kn
    acov = np.array([x[:n - k] @ x[k:] / n for k in range(mmax + 1)])
    if acov[0] == 0:
        return 1.0
    rho, crit = acov[1:] / acov[0], 2 * math.sqrt(math.log10(n) / n)
    mhat = next((m for m in range(1, mmax - kn + 1) if np.all(np.abs(rho[m:m + kn]) < crit)), mmax)
    big_m = min(2 * mhat, mmax)
    k = np.arange(-big_m, big_m + 1)
    t = np.abs(k / big_m)
    flat_top = np.where(t <= .5, 1, np.where(t <= 1, 2 * (1 - t), 0))
    g, spectrum = np.sum(flat_top * np.abs(k) * acov[np.abs(k)]), np.sum(flat_top * acov[np.abs(k)])
    b = (2 * g ** 2 / (4 / 3 * spectrum ** 2)) ** (1 / 3) * n ** (1 / 3)
    return float(min(max(b, 1.0), 3 * math.sqrt(n), n / 3))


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


def calibrate(rows, policy, sims=2000, days=300, block=None, seed=0):
    """Null percentiles of max-feature PSI. block=None uses the automatic block length."""
    pool = np.array([[r[f] for f in FEATURES] for r in complete_rows(rows)])
    lengths = {f: round(block_length(pool[:, j]), 1) for j, f in enumerate(FEATURES)}
    block = block or math.ceil(max(lengths.values()))
    paths = null_paths(pool, policy, sims, days, block, seed)
    q = {p: float(np.quantile(paths, p / 100)) for p in (50, 95, 99, 99.9)}
    thresholds = {"warning": round(q[95], 3), "retrain": round(q[99], 3), "severe": round(q[99.9], 3)}
    return {
        "pool_rows": len(pool), "pool_start": complete_rows(rows)[0]["date"],
        "pool_end": complete_rows(rows)[-1]["date"], "sims": sims, "days": days, "block": block,
        "block_lengths": lengths,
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
    parser.add_argument("--block", type=int, help="override the automatic block length")
    args = parser.parse_args()
    bars, rejected = load_offline(args.csv)
    rows = build_dataset([b for b in bars if b["date"] < args.before])
    print(json.dumps(calibrate(rows, Policy(), sims=args.sims, block=args.block), indent=2))
