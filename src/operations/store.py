"""Durable replay decisions, receipts and lifecycle evidence."""

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.data.ingestion import iso_date
from src.model import canonical, write_atomic

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    session_id TEXT NOT NULL, roll_no TEXT NOT NULL, event_id TEXT NOT NULL,
    payload BLOB NOT NULL, deadline TEXT NOT NULL, receipt BLOB,
    attempted INTEGER NOT NULL DEFAULT 0, sending INTEGER NOT NULL DEFAULT 0, terminal INTEGER NOT NULL DEFAULT 0,
    source_close REAL, truth INTEGER, retry_at TEXT,
    PRIMARY KEY (session_id, roll_no, event_id)
);
CREATE TABLE IF NOT EXISTS agent_events (
    evidence_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, roll_no TEXT NOT NULL,
    payload BLOB NOT NULL, terminal INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS agent_receipts (
    evidence_id TEXT PRIMARY KEY REFERENCES agent_events(evidence_id), receipt BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS model_registry (
    model_sha256 TEXT PRIMARY KEY, model_version TEXT NOT NULL, manifest BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS model_promotions (
    id INTEGER PRIMARY KEY, timestamp_utc TEXT NOT NULL, model_sha256 TEXT NOT NULL
        REFERENCES model_registry(model_sha256), previous_sha256 TEXT
);
CREATE TABLE IF NOT EXISTS drift_metrics (
    evidence_id TEXT PRIMARY KEY REFERENCES agent_events(evidence_id), details BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS retraining_runs (
    evidence_id TEXT PRIMARY KEY REFERENCES agent_events(evidence_id),
    job BLOB NOT NULL, outcome BLOB
);
CREATE TABLE IF NOT EXISTS prediction_attempts (
    id INTEGER PRIMARY KEY, entry BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS evidence_attempts (
    id INTEGER PRIMARY KEY, entry BLOB NOT NULL
);
-- Market history: development CSV plus every replay snapshot (latest snapshot wins).
CREATE TABLE IF NOT EXISTS bars (
    date TEXT PRIMARY KEY, records BLOB NOT NULL, source TEXT NOT NULL, received_utc TEXT NOT NULL
);
"""


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class Store:
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            try:
                yield conn
            finally:
                if conn.in_transaction:
                    conn.rollback()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(predictions)")}
            if "sending" not in columns:
                conn.execute("ALTER TABLE predictions ADD COLUMN sending INTEGER NOT NULL DEFAULT 0")
            if "retry_at" not in columns:
                conn.execute("ALTER TABLE predictions ADD COLUMN retry_at TEXT")
            conn.commit()

    def prediction(self, key):
        with self.connect() as conn:
            return conn.execute(
                "SELECT * FROM predictions WHERE session_id=? AND roll_no=? AND event_id=?", key
            ).fetchone()

    def reserve(self, payload, deadline, source_close):
        key = tuple(payload[k] for k in ("session_id", "roll_no", "event_id"))
        with self.connect() as conn:
            conn.execute("""INSERT OR IGNORE INTO predictions
                (session_id, roll_no, event_id, payload, deadline, source_close)
                VALUES (?, ?, ?, ?, ?, ?)""", (*key, canonical(payload), deadline, source_close))
            conn.commit()
        return self.prediction(key)

    def mark_sending(self, row):
        with self.connect() as conn:
            conn.execute("""UPDATE predictions SET sending=1 WHERE session_id=? AND roll_no=? AND event_id=?""",
                         tuple(row[k] for k in ("session_id", "roll_no", "event_id")))
            conn.commit()

    def attempt_prediction(self, row, status, receipt, error, terminal, retry_at=None):
        key = tuple(row[k] for k in ("session_id", "roll_no", "event_id"))
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            saved = conn.execute("""SELECT attempted, receipt FROM predictions
                WHERE session_id=? AND roll_no=? AND event_id=?""", key).fetchone()
            entry = dict(zip(("session_id", "roll_no", "event_id"), key))
            entry.update(timestamp_utc=utc_now(), attempt_no=saved["attempted"] + 1,
                         payload=json.loads(row["payload"]), http_status=status, receipt=receipt, error=error)
            conn.execute("INSERT INTO prediction_attempts(entry) VALUES (?)", (canonical(entry),))
            conn.execute("""UPDATE predictions SET attempted=attempted+1, receipt=COALESCE(receipt, ?),
                terminal=MAX(terminal, ?), retry_at=? WHERE session_id=? AND roll_no=? AND event_id=?""",
                         (canonical(receipt) if receipt else None, int(terminal), retry_at, *key))
            conn.commit()
        return bool(receipt and saved["receipt"] is None)

    def latest(self, session, roll):
        with self.connect() as conn:
            return conn.execute("""SELECT * FROM predictions WHERE session_id=? AND roll_no=?
                AND (attempted>0 OR sending=1) ORDER BY rowid DESC LIMIT 1""", (session, roll)).fetchone()

    def last_receipt(self, session, roll):
        with self.connect() as conn:
            row = conn.execute("""SELECT receipt FROM predictions WHERE session_id=?
                AND roll_no=? AND receipt IS NOT NULL ORDER BY rowid DESC LIMIT 1""",
                               (session, roll)).fetchone()
        return json.loads(row["receipt"])["receipt_id"] if row else None

    def unsettled(self, session, roll, current_event):
        with self.connect() as conn:
            return conn.execute("""SELECT * FROM predictions WHERE session_id=? AND roll_no=?
                AND event_id IS NOT ? AND (attempted>0 OR sending=1) AND receipt IS NULL AND terminal=0
                ORDER BY rowid""", (session, roll, current_event)).fetchall()

    def last_event(self, session, roll, action, exclude_outcome=None):
        with self.connect() as conn:
            row = conn.execute("""SELECT payload FROM agent_events WHERE session_id=? AND roll_no=?
                AND json_extract(payload, '$.action')=? AND json_extract(payload, '$.outcome') IS NOT ?
                ORDER BY rowid DESC LIMIT 1""", (session, roll, action, exclude_outcome)).fetchone()
        return json.loads(row["payload"]) if row else None

    def blocked_retrain(self, session, roll):
        entry = self.last_event(session, roll, "RETRAIN_REQUESTED")
        return entry if entry and entry["outcome"] == "BLOCKED" else None

    def settle(self, session, roll, closes):
        with self.connect() as conn:
            rows = conn.execute("""SELECT event_id, payload, source_close FROM predictions
                WHERE session_id=? AND roll_no=? AND receipt IS NOT NULL
                AND truth IS NULL AND source_close IS NOT NULL""", (session, roll)).fetchall()
            for row in rows:
                payload = json.loads(row["payload"])
                current = closes.get(payload["as_of"], row["source_close"])  # repaired close wins
                if payload["target_date"] in closes:
                    conn.execute("""UPDATE predictions SET truth=? WHERE session_id=?
                        AND roll_no=? AND event_id=? AND truth IS NULL""",
                                 (int(closes[payload["target_date"]] > current), session, roll, row["event_id"]))
            conn.commit()

    def history(self, session, roll):
        with self.connect() as conn:
            rows = conn.execute("""SELECT payload, truth FROM predictions WHERE session_id=?
                AND roll_no=? AND receipt IS NOT NULL AND truth IS NOT NULL""", (session, roll)).fetchall()
        return [dict(payload, date=payload["as_of"], truth=row["truth"])
                for row in rows if (payload := json.loads(row["payload"]))["status"] == "PREDICTED"]

    def event(self, session, roll, event, action, outcome, model=None, details=None, job=None):
        envelope = dict(schema_version="1.0", roll_no=roll, session_id=session, event_id=event,
                        evidence_id=uuid4().hex, timestamp_utc=utc_now(), action=action,
                        outcome=outcome, model_version=model, details=details or {})
        with self.connect() as conn:
            conn.execute("""INSERT INTO agent_events(evidence_id, session_id, roll_no, payload)
                VALUES (?, ?, ?, ?)""", (envelope["evidence_id"], session, roll, canonical(envelope)))
            if action == "DRIFT_CHECK":
                conn.execute("INSERT INTO drift_metrics VALUES (?, ?)",
                             (envelope["evidence_id"], canonical(envelope["details"])))
            if job is not None:
                conn.execute("INSERT INTO retraining_runs VALUES (?, ?, NULL)",
                             (envelope["evidence_id"], canonical(job)))
            conn.commit()
        return envelope

    def events(self, session, roll, limit=100, pending=False):
        query = "SELECT payload FROM agent_events WHERE session_id=? AND roll_no=?"
        order = " ORDER BY rowid DESC LIMIT ?"
        if pending:
            query += " AND terminal=0"
            order = " ORDER BY rowid LIMIT ?"
        with self.connect() as conn:
            rows = conn.execute(query + order, (session, roll, limit)).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def attempt_evidence(self, payload, status, receipt, error, terminal):
        entry = dict(payload=payload, http_status=status, receipt=receipt,
                     timestamp_utc=utc_now(), error=error)
        with self.connect() as conn:
            conn.execute("INSERT INTO evidence_attempts(entry) VALUES (?)", (canonical(entry),))
            if receipt:
                conn.execute("INSERT OR IGNORE INTO agent_receipts VALUES (?, ?)",
                             (payload["evidence_id"], canonical(receipt)))
            if terminal:
                conn.execute("UPDATE agent_events SET terminal=1 WHERE evidence_id=?",
                             (payload["evidence_id"],))
            conn.commit()

    def sync_model(self, manifest, promoted=False):
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            sha = manifest["model_sha256"]
            conn.execute("INSERT OR IGNORE INTO model_registry VALUES (?, ?, ?)",
                         (sha, manifest["model_version"], canonical(manifest)))
            if promoted:
                prior = conn.execute("SELECT model_sha256 FROM model_promotions ORDER BY id DESC LIMIT 1").fetchone()
                previous = prior[0] if prior else None
                if previous != sha:
                    conn.execute("""INSERT INTO model_promotions(timestamp_utc, model_sha256, previous_sha256)
                        VALUES (?, ?, ?)""", (utc_now(), sha, previous))
            conn.commit()

    def pending_training(self, session, roll):
        with self.connect() as conn:
            return conn.execute("""SELECT r.evidence_id, r.job FROM retraining_runs r
                JOIN agent_events e ON e.evidence_id=r.evidence_id WHERE e.session_id=?
                AND e.roll_no=? AND r.outcome IS NULL ORDER BY e.rowid LIMIT 1""",
                                (session, roll)).fetchone()

    def last_training_cutoff(self, session, roll):
        with self.connect() as conn:
            row = conn.execute("""SELECT r.outcome FROM retraining_runs r
                JOIN agent_events e ON e.evidence_id=r.evidence_id
                WHERE e.session_id=? AND e.roll_no=? AND r.outcome IS NOT NULL
                ORDER BY e.rowid DESC LIMIT 1""", (session, roll)).fetchone()
        return json.loads(row["outcome"]).get("last_attempt_labelled_through") if row else None

    def finish_training(self, evidence_id, outcome):
        with self.connect() as conn:
            conn.execute("UPDATE retraining_runs SET outcome=? WHERE evidence_id=?",
                         (canonical(outcome), evidence_id))
            conn.commit()

    def seed_bars(self, records, source):
        """Load development history; never overwrites bars already received from replay."""
        return self._put_bars(records, source, replace=False)

    def upsert_bars(self, records, source):
        """Make a snapshot authoritative for the dates it covers.

        Dates inside the snapshot's range that it no longer contains are removed, so a
        repaired or withdrawn bar does not linger. Raw records are kept (one JSON array per
        date, so duplicates stay visible to validation). Returns records without a usable date.
        """
        return self._put_bars(records, source, replace=True)

    def _put_bars(self, records, source, replace):
        by_date, undated = {}, []
        for record in records if isinstance(records, list) else []:
            try:
                by_date.setdefault(iso_date(str(record["date"]).strip()), []).append(record)
            except (TypeError, KeyError, ValueError):
                undated.append(record)
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if replace and by_date:
                conn.execute(f"""DELETE FROM bars WHERE date BETWEEN ? AND ?
                    AND date NOT IN ({",".join("?" * len(by_date))})""",
                             (min(by_date), max(by_date), *by_date))
            verb = "INSERT OR REPLACE" if replace else "INSERT OR IGNORE"
            conn.executemany(f"{verb} INTO bars VALUES (?, ?, ?, ?)",
                             [(day, json.dumps(group), source, utc_now()) for day, group in by_date.items()])
            conn.commit()
        return undated

    def bar_records(self, through=None):
        """Raw stored records up to `through`, in date order, tagged with their source."""
        with self.connect() as conn:
            rows = conn.execute("SELECT records, source FROM bars WHERE date <= ? ORDER BY date",
                                (through or "9999-12-31",)).fetchall()
        return [dict(record, _source=row["source"]) for row in rows for record in json.loads(row["records"])]

    def training_requested(self):
        with self.connect() as conn:
            return conn.execute("SELECT 1 FROM retraining_runs LIMIT 1").fetchone() is not None

    def performance(self, session, roll):
        """Accepted-record coverage and skill on settled labels (truth never leaves this store)."""
        with self.connect() as conn:
            rows = conn.execute("""SELECT payload, truth FROM predictions WHERE session_id=?
                AND roll_no=? AND receipt IS NOT NULL ORDER BY rowid""", (session, roll)).fetchall()
        payloads = [(json.loads(row["payload"]), row["truth"]) for row in rows]
        scored = [(p["probability_up"], truth) for p, truth in payloads
                  if p["status"] == "PREDICTED" and truth is not None]
        result = {"accepted": len(payloads),
                  "predicted": sum(p["status"] == "PREDICTED" for p, _ in payloads),
                  "settled": len(scored), "accuracy": None, "balanced_accuracy": None, "brier": None}
        result["coverage"] = result["predicted"] / len(payloads) if payloads else None
        if scored:
            hits = [(p > .5) == bool(t) for p, t in scored]
            result["accuracy"] = sum(hits) / len(scored)
            result["brier"] = sum((p - t) ** 2 for p, t in scored) / len(scored)
            if len({t for _, t in scored}) == 2:
                recall = [sum(h for h, (_, t) in zip(hits, scored) if t == c)
                          / sum(t == c for _, t in scored) for c in (0, 1)]
                result["balanced_accuracy"] = sum(recall) / 2
        return result

    def export(self):
        """Regenerate JSONL from SQLite, including attempts recovered after a restart."""
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for name, query in (
                ("predictions.jsonl", "SELECT entry FROM prediction_attempts ORDER BY id"),
                ("agent_events.jsonl", "SELECT payload FROM agent_events ORDER BY rowid"),
                ("agent_receipts.jsonl", "SELECT entry FROM evidence_attempts ORDER BY id"),
            ):
                write_atomic(self.path.parent / name, b"".join(row[0] + b"\n" for row in conn.execute(query)))
