"""Causal features and next-session label alignment."""

import math

import numpy as np

# Row t uses sessions <= t only. Every feature is unitless (no price levels), so an uptrend
# alone does not move it outside the reference range.
FEATURES = ("ret_1d", "ret_5d", "ret_10d", "vol_5", "vol_20", "hl_range", "close_pos",
            "gap", "volume_z", "rsi_14")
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
    def col(key):
        return np.array([b[key] for b in bars], dtype=float)

    opening, high, low, close, volume = (col(k) for k in ("open", "high", "low", "close", "volume"))
    prev_close = _lag(close, 1)
    ret_1d = _change(close, prev_close)
    delta = close - prev_close
    gain, loss = np.clip(delta, 0, None), np.clip(-delta, 0, None)  # NaN stays NaN
    avg_gain, avg_loss = _trailing(gain, 14, np.mean), _trailing(loss, 14, np.mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100 * avg_gain / (avg_gain + avg_loss)
        hl_range = (high - low) / close
        close_pos = np.where(high > low, (close - low) / (high - low), 0.5)  # flat bar: middle
        log_volume = np.where(volume > 0, np.log(volume), np.nan)        # zero volume: undefined
    rsi = np.where(avg_gain + avg_loss == 0, 50.0, rsi)  # flat window: neutral
    volume_mean, volume_std = _trailing(log_volume, 20, np.mean), _trailing(log_volume, 20, _std)

    columns = {
        "ret_1d": ret_1d,
        "ret_5d": _change(close, _lag(close, 5)),
        "ret_10d": _change(close, _lag(close, 10)),
        "vol_5": _trailing(ret_1d, 5, _std),     # std of 1-day returns: unitless
        "vol_20": _trailing(ret_1d, 20, _std),
        "hl_range": hl_range,
        "close_pos": np.where(np.isnan(hl_range), np.nan, close_pos),
        "gap": _change(opening, prev_close),
        "volume_z": np.where(volume_std > 0, (log_volume - volume_mean) / np.where(volume_std > 0, volume_std, 1), np.nan),
        "rsi_14": rsi,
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
