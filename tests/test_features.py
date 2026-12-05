import math
from datetime import date, timedelta

import numpy as np
import pytest

from src.data.features import FEATURES, WARMUP, build_dataset, training_arrays
from src.data.ingestion import clean, load_offline, load_replay


def make_records(closes, volumes=None):
    start = date(2024, 1, 1)
    volumes = volumes or [1000 + 10 * i for i in range(len(closes))]
    records = []
    for i, (c, v) in enumerate(zip(closes, volumes)):
        o = c * (1 + 0.003 * math.cos(i))
        records.append({"date": (start + timedelta(days=i)).isoformat(), "open": o,
                        "high": max(o, c) + 1 + 0.1 * (i % 3), "low": min(o, c) - 1, "close": c,
                        "volume": v})
    return records


def make_bars(closes, volumes=None):
    return clean(make_records(closes, volumes), "test")[0]


CLOSES = [100 + 3 * math.sin(i) + 0.2 * i for i in range(40)]


def test_feature_values_match_definitions():
    records = make_records(CLOSES)
    rows = build_dataset(clean(records, "test")[0])
    c, t = np.array(CLOSES), 25
    bar = records[t]
    returns = c[1:] / c[:-1] - 1  # returns[k] is the return into session k+1
    row = rows[t]
    assert row["ret_1d"] == pytest.approx(c[t] / c[t - 1] - 1)
    assert row["ret_5d"] == pytest.approx(c[t] / c[t - 5] - 1)
    assert row["ret_10d"] == pytest.approx(c[t] / c[t - 10] - 1)
    assert row["vol_5"] == pytest.approx(returns[t - 5:t].std(ddof=1))
    assert row["vol_20"] == pytest.approx(returns[t - 20:t].std(ddof=1))
    diffs = np.diff(c)[t - 14:t]
    gain, loss = diffs.clip(0).mean(), (-diffs).clip(0).mean()
    assert row["rsi_14"] == pytest.approx(100 - 100 / (1 + gain / loss))
    assert row["hl_range"] == pytest.approx((bar["high"] - bar["low"]) / c[t])
    assert row["close_pos"] == pytest.approx((c[t] - bar["low"]) / (bar["high"] - bar["low"]))
    assert row["gap"] == pytest.approx(bar["open"] / c[t - 1] - 1)
    log_v = np.log([r["volume"] for r in records[t - 19:t + 1]])
    assert row["volume_z"] == pytest.approx((log_v[-1] - log_v.mean()) / log_v.std(ddof=1))


def test_features_are_unitless():
    """Scaling every price by 10x (an uptrend's effect on levels) leaves features unchanged."""
    base = build_dataset(make_bars(CLOSES))
    records = make_records(CLOSES)
    for r in records:
        r.update({k: r[k] * 10 for k in ("open", "high", "low", "close")})
    scaled = build_dataset(clean(records, "test")[0])
    for a, b in zip(base, scaled):
        for f in FEATURES:
            if f != "hl_range":  # high/low offsets in make_records are additive, not scaled
                assert a[f] == pytest.approx(b[f]), f


def test_rsi_edges_and_zero_volume_are_safe():
    rising = build_dataset(make_bars([100 + i for i in range(20)]))
    flat = build_dataset(make_bars([100.0] * 20))
    assert rising[-1]["rsi_14"] == 100
    assert flat[-1]["rsi_14"] == 50
    constant = build_dataset(make_bars([100.0] * 25, [5] * 25))
    assert constant[-1]["volume_z"] is None  # zero std
    zero = build_dataset(make_bars([100.0] * 25, [0] + [5 + i for i in range(24)]))
    assert zero[19]["volume_z"] is None and zero[20]["volume_z"] is not None  # log(0) window
    flat = clean([{"date": "2024-01-01", "open": 5, "high": 5, "low": 5, "close": 5, "volume": 1}], "t")[0]
    assert build_dataset(flat)[0]["close_pos"] == 0.5


def test_warmup_rows_are_incomplete_then_complete():
    rows = build_dataset(make_bars(CLOSES))
    assert all(any(r[f] is None for f in FEATURES) for r in rows[:WARMUP])
    assert all(r[f] is not None for r in rows[WARMUP:] for f in FEATURES)
    x, y, dates = training_arrays(rows)
    assert len(y) == len(CLOSES) - WARMUP - 1  # minus warm-up and the unlabeled last row
    assert dates[0] == rows[WARMUP]["date"]
    assert not np.isnan(x).any()


def test_target_is_next_session_direction():
    closes = [10, 11, 11, 9, 12]
    rows = build_dataset(make_bars(closes))
    assert [r["target"] for r in rows] == [1, 0, 0, 1, None]  # equal close is 0
    assert [r["target_date"] for r in rows[:-1]] == [r["date"] for r in rows[1:]]
    assert rows[-1]["target_date"] is None


def test_unsorted_input_is_sorted_and_source_kept():
    records = make_records(CLOSES)
    rows = build_dataset(load_replay(records[::-1], "s1")[0])
    assert [r["date"] for r in rows] == sorted(r["date"] for r in records)
    assert {r["source"] for r in rows} == {"replay:s1"}
    _, _, dates = training_arrays(rows)
    assert dates == sorted(dates)


def test_invalid_records_block_windows_and_labels():
    records = make_records(CLOSES)
    bad = 20
    records[bad]["close"] = ""                  # missing value
    records[5]["low"] = records[5]["high"] + 1  # inconsistent OHLC
    records.append(dict(records[12]))           # duplicate date
    records.append({"date": "2024-13-01", "close": 1})
    bars, rejected = clean(records, "test")
    assert {(r["date"], r["reason"]) for r in rejected} == {
        (records[bad]["date"], "missing close"), (records[5]["date"], "inconsistent OHLC"),
        (records[12]["date"], "duplicate date"), ("2024-13-01", "invalid date")}
    assert len(bars) == len(CLOSES)  # bad sessions stay as placeholders, bad date dropped

    rows = build_dataset(bars)
    assert rows[bad]["close"] is None and rows[bad]["target"] is None
    assert rows[bad - 1]["target"] is None      # next session unknown: no label
    assert rows[bad + 1]["ret_1d"] is None      # no return across the gap
    assert rows[bad + 1]["gap"] is None         # no previous close
    assert rows[bad + 19]["vol_20"] is None     # window still contains the gap
    assert rows[bad + 6]["vol_5"] is not None   # window has passed the gap
    x, _, dates = training_arrays(rows)
    assert records[bad]["date"] not in dates and not np.isnan(x).any()


def test_no_future_data_leaks_into_features():
    full = build_dataset(make_bars(CLOSES))
    for cut in (WARMUP + 1, 30, len(CLOSES) - 1):
        prefix = build_dataset(make_bars(CLOSES[:cut]))
        for a, b in zip(prefix, full):
            assert {f: a[f] for f in FEATURES} == {f: b[f] for f in FEATURES}
    shocked = CLOSES[:30] + [c * 5 for c in CLOSES[30:]]
    changed = build_dataset(make_bars(shocked))
    assert [{f: r[f] for f in FEATURES} for r in changed[:30]] == \
           [{f: r[f] for f in FEATURES} for r in full[:30]]
    assert changed[29]["target"] == 1  # only the label sees session 30


def test_offline_loader_filters_symbol(tmp_path):
    path = tmp_path / "multi.csv"
    path.write_text("date,open,high,low,close,volume,Name\n"
                    "2024-01-02,1,2,0.5,1.5,100,AAA\n"
                    "2024-01-02,10,12,9,11,200,NVDA\n"
                    "2024-01-03,11,13,10,12,,NVDA\n")
    bars, rejected = load_offline(path)
    assert [b["date"] for b in bars] == ["2024-01-02", "2024-01-03"]
    assert bars[0]["close"] == 11 and bars[0]["source"] == "offline:multi.csv"
    assert rejected == [{"date": "2024-01-03", "reason": "missing volume"}]
