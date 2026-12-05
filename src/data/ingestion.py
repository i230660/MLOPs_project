"""Read and validate historical OHLCV data."""

import csv
import io
import json
import math
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

OHLCV = ("open", "high", "low", "close", "volume")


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


def _problem(record):
    """Return why an OHLCV record is unusable, or None if it is valid."""
    values = []
    for key in OHLCV:
        raw = record.get(key)
        if raw is None or isinstance(raw, bool) or (isinstance(raw, str) and not raw.strip()):
            return f"missing {key}"
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return f"non-numeric {key}"
        if not math.isfinite(value):
            return f"non-finite {key}"
        values.append(value)
    opening, high, low, close, volume = values
    if min(opening, high, low, close) <= 0:
        return "non-positive price"
    if volume < 0 or volume != int(volume):
        return "invalid volume"
    if not low <= min(opening, close) <= max(opening, close) <= high:
        return "inconsistent OHLC"
    return None


def clean(records, source):
    """Sort records by date and neutralise invalid sessions.

    Returns (bars, rejected). An invalid or duplicated session keeps its date
    with NaN values, so rolling windows and next-session labels never bridge
    over it. Records without a valid YYYY-MM-DD date cannot be placed and are
    dropped. Every bar carries its source.
    """
    by_date, rejected = {}, []
    for record in records:
        if not isinstance(record, dict):
            rejected.append({"date": None, "reason": "not an object"})
            continue
        try:
            day = iso_date(str(record.get("date", "")).strip())
        except ValueError:
            rejected.append({"date": record.get("date"), "reason": "invalid date"})
            continue
        by_date.setdefault(day, []).append(record)

    bars = []
    for day in sorted(by_date):
        group = by_date[day]
        reason = "duplicate date" if len(group) > 1 else _problem(group[0])
        if reason:
            rejected.append({"date": day, "reason": reason})
        bar = {"date": day, "source": group[0].get("_source", source)}
        bar.update({key: math.nan if reason else float(group[0][key]) for key in OHLCV})
        bars.append(bar)
    return bars, rejected


def _csv_records(file, symbol):
    """Rows of date + OHLCV; header names are matched case-insensitively and extra columns
    are ignored. A Name/symbol/ticker column, if present, keeps only `symbol` rows."""
    reader = csv.DictReader(file)
    columns = {name.strip().lower(): name for name in reader.fieldnames or []}
    if not {"date", *OHLCV} <= columns.keys():
        raise ValueError("CSV needs date, open, high, low, close and volume columns")
    ticker = next((columns[k] for k in ("name", "symbol", "ticker") if k in columns), None)
    return [{k: row[columns[k]] for k in ("date", *OHLCV)} for row in reader
            if ticker is None or str(row[ticker]).strip().upper() == symbol]


def read_records(path, symbol="NVDA"):
    """Raw rows of a local OHLCV CSV: a six-column snapshot or the multi-stock file with Name."""
    path = Path(path)
    with open(path, encoding="utf-8-sig", newline="") as file:
        records = _csv_records(file, symbol)
    if not records:
        raise ValueError(f"No {symbol} rows in {path.name}")
    return records


def _number(value):
    """CSV text to a JSON number; blank, non-numeric or non-finite values become null."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() and "." not in str(value) else number


def parse_dataset(data, symbol="NVDA"):
    """OHLCV records from dataset bytes (CSV, a JSON array, or JSON {"bars": [...]}), or None
    when the bytes are not an OHLCV dataset. Values are kept as given, never repaired:
    malformed rows reach validation and are quarantined there."""
    text = data.decode("utf-8-sig", errors="replace").strip()
    try:
        loaded = json.loads(text)
    except ValueError:
        try:
            records = _csv_records(io.StringIO(text), symbol)
        except (ValueError, csv.Error):
            return None
        records = [{"date": r["date"], **{k: _number(r[k]) for k in OHLCV}} for r in records]
    else:
        records = loaded.get("bars") if isinstance(loaded, dict) else loaded
        if not isinstance(records, list) or not all(isinstance(r, dict) and "date" in r for r in records):
            return None
    return records or None


def load_offline(path, symbol="NVDA"):
    return clean(read_records(path, symbol), f"offline:{Path(path).name}")


def load_replay(records, session_id):
    """Clean bars already delivered by the assignment replay; no network access here."""
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty bar array")
    return clean(records, f"replay:{session_id}")
