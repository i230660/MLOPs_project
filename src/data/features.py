"""Causal features and next-session label alignment.

features()/labeled() are the original set used by src.model.train;
build_dataset() is the assignment pipeline below.
"""

import math

import numpy as np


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


# ---------------------------------------------------------------------------
# Assignment feature pipeline. Row t uses closes/volumes from sessions <= t only.

FEATURES = ("ret_1d", "ret_5d", "ret_10d", "ma_5", "ma_20",
            "vol_5", "vol_20", "rsi_14", "volume_chg_1d", "volume_chg_5d")
WARMUP = 20  # sessions of history before every feature is defined (vol_20 needs 21 closes)


def _lag(x, k):
    """Value k sessions earlier; NaN while history is too short."""
    out = np.full(len(x), np.nan)
    if len(x) > k:
        out[k:] = x[:len(x) - k]
    return out


def _change(now, before):
    """now / before - 1, NaN when before is zero or either value is missing."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = now / before - 1
    return np.where(np.isfinite(out), out, np.nan)


def _trailing(x, n, fn):
    """fn over the n values ending at each row; NaN until the window is full or if it holds NaN."""
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1:] = fn(np.lib.stride_tricks.sliding_window_view(x, n), axis=1)
    return out


def _std(window, axis):
    return np.std(window, axis=axis, ddof=1)


def build_dataset(bars):
    """Return one dict per session: date, source, close, features, target, target_date.

    target = 1 if the next session's close is higher than this close, else 0;
    None for the last session or when either session is invalid.
    """
    close = np.array([b["close"] for b in bars], dtype=float)
    volume = np.array([b["volume"] for b in bars], dtype=float)
    ret_1d = _change(close, _lag(close, 1))
    delta = close - _lag(close, 1)
    gain, loss = np.clip(delta, 0, None), np.clip(-delta, 0, None)  # NaN stays NaN
    avg_gain, avg_loss = _trailing(gain, 14, np.mean), _trailing(loss, 14, np.mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100 * avg_gain / (avg_gain + avg_loss)
    rsi = np.where(avg_gain + avg_loss == 0, 50.0, rsi)  # flat window: neutral

    columns = {
        "ret_1d": ret_1d,
        "ret_5d": _change(close, _lag(close, 5)),
        "ret_10d": _change(close, _lag(close, 10)),
        "ma_5": _trailing(close, 5, np.mean),
        "ma_20": _trailing(close, 20, np.mean),
        "vol_5": _trailing(ret_1d, 5, _std),
        "vol_20": _trailing(ret_1d, 20, _std),
        "rsi_14": rsi,
        "volume_chg_1d": _change(volume, _lag(volume, 1)),
        "volume_chg_5d": _change(volume, _lag(volume, 5)),
    }

    rows = []
    for i, bar in enumerate(bars):
        nxt = bars[i + 1] if i + 1 < len(bars) else None
        known = nxt is not None and math.isfinite(close[i]) and math.isfinite(nxt["close"])
        row = {"date": bar["date"], "source": bar["source"],
               "close": float(close[i]) if math.isfinite(close[i]) else None}
        row.update({name: float(v[i]) if math.isfinite(v[i]) else None for name, v in columns.items()})
        row["target"] = int(nxt["close"] > close[i]) if known else None
        row["target_date"] = nxt["date"] if nxt else None
        rows.append(row)
    return rows


def training_arrays(rows):
    """Chronological X, y and dates for rows with every feature and a known target. Never shuffled."""
    ready = [r for r in rows if r["target"] is not None and all(r[f] is not None for f in FEATURES)]
    x = np.array([[r[f] for f in FEATURES] for r in ready], dtype=float).reshape(-1, len(FEATURES))
    return x, np.array([r["target"] for r in ready], dtype=int), [r["date"] for r in ready]


if __name__ == "__main__":
    import argparse
    import csv
    import logging

    from src.data.ingestion import load_offline

    parser = argparse.ArgumentParser(description="Build NVDA features from an offline OHLCV CSV.")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--symbol", default="NVDA")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    bars, rejected = load_offline(args.input, args.symbol)
    for item in rejected:
        logging.warning("Rejected %s: %s", item["date"], item["reason"])
    rows = build_dataset(bars)
    with open(args.output, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    logging.info("Wrote %d rows (%d trainable, %d rejected) to %s",
                 len(rows), len(training_arrays(rows)[1]), len(rejected), args.output)
