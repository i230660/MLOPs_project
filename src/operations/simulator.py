"""Replay a dataset through the instructor API contract, in process.

The real replay worker (src/operations/replay.py) talks to this through an httpx
MockTransport, so a dataset URL runs the identical workflow: session polling, snapshot
fetch, validation, drift, decision, payload persisted before POST, receipts, evidence,
retraining and settlement. No network calls are made and nothing is repaired: each
event's snapshot is the raw dataset records up to that day.
"""

import hashlib
import json
from bisect import bisect_left, bisect_right
from datetime import date, timedelta
from threading import Lock

import httpx

from src.data.features import WARMUP
from src.operations.replay import now
from src.operations.store import utc_now

MAX_GAP_DAYS = 10  # longest market closure between consecutive sessions is well under this


def _day(record):
    try:
        value = str(record.get("date", "")).strip()
        return value if date.fromisoformat(value).isoformat() == value else None
    except ValueError:
        return None


class DatasetCentral:
    """One session over a dataset. Events open in date order after `history_through`; each
    stays open until its prediction is accepted or `window` seconds pass. The session waits
    (phase WAITING) until ready() is true, e.g. a model is serving, for up to `warm_up`."""

    def __init__(self, records, session_id, history_through=None, window=30.0,
                 ready=lambda: True, warm_up=600.0):
        self.records = sorted((r for r in records if _day(r)), key=_day)
        self.keys = [_day(r) for r in self.records]
        self.days = sorted(set(self.keys))
        self.note = None
        if history_through is None:  # no development history: first 60% warms the model up
            self.first = int(len(self.days) * .6)
            self.note = f"No development history: the first {self.first} sessions are warm-up."
        else:
            self.first = bisect_right(self.days, history_through)
            new = self.days[self.first] if self.first < len(self.days) else None
            gap = (date.fromisoformat(new) - date.fromisoformat(history_through)).days if new else 0
            if gap > MAX_GAP_DAYS:
                # Not a continuation: windows across the gap compare prices years apart (and
                # across splits), so the first WARMUP+1 new sessions are history, not events.
                self.first += WARMUP + 1
                self.note = (f"The dataset starts {new}, {gap} days after the development data "
                             f"ends ({history_through}); its first {WARMUP + 1} sessions are "
                             "warm-up so no forecast uses features spanning the gap.")
        self.total = len(self.days) - 1 - self.first  # the last day only settles the final event
        if self.total < 1:
            raise ValueError(f"The dataset has no trading days to forecast after {history_through} "
                             "(the end of the development data)")
        self.session_id, self.window = session_id, window
        self.phase, self.index, self.deadline, self.cutoff = "WAITING", 0, None, None
        self.predictions, self.evidence = {}, {}
        self.ready, self.waiting_until = ready, now() + timedelta(seconds=warm_up)
        self.lock = Lock()

    @property
    def done(self):
        return len(self.predictions)

    def event_id(self):
        return f"evt-{self.index:04d}" if self.phase == "OPEN" else None

    def visible(self):
        """Index into days of the latest visible session."""
        return {"WAITING": self.first - 1, "OPEN": self.first + self.index}.get(self.phase, len(self.days) - 1)

    def advance(self):
        if self.phase == "WAITING" and (self.ready() or now() >= self.waiting_until):
            self.phase = "OPEN"
        elif self.phase == "OPEN" and (self.event_id() in self.predictions or now() >= self.deadline):
            self.index += 1
        else:
            return
        if self.phase == "OPEN" and self.index >= self.total:
            self.phase, self.cutoff = "FINISHED", (now() + timedelta(minutes=10)).isoformat()
        elif self.phase == "OPEN":
            self.deadline = now() + timedelta(seconds=self.window)

    def session(self):
        k, active = self.visible(), self.phase == "OPEN"
        return {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase,
                "event_id": self.event_id(), "as_of": self.days[k] if k >= 0 else None,
                "next_session": self.days[k + 1] if active else None,
                "deadline_utc": self.deadline.isoformat() if active else None,
                "poll_seconds": 0.05, "evidence_deadline_utc": self.cutoff}

    def snapshot(self, limit):
        k = self.visible()
        bars = []
        if k >= 0:
            lo = bisect_left(self.keys, self.days[max(0, k - limit + 1)])
            bars = self.records[lo:bisect_right(self.keys, self.days[k])]
        s = self.session()
        return {"session_id": self.session_id, "event_id": s["event_id"], "as_of": s["as_of"], "bars": bars}

    def accept(self, store, key, body, current=True):
        if key in store:
            same = store[key][0] == body
            return httpx.Response(200 if same else 409, json=store[key][1] if same else
                                  {"error_code": "CONFLICT", "message": "different payload for this key"})
        if not current:
            return httpx.Response(409, json={"error_code": "CLOSED", "message": "event is not open"})
        store[key] = (body, {"receipt_id": hashlib.sha256(f"{self.session_id}/{key}".encode()).hexdigest()[:24],
                             "accepted_at": utc_now(), "status": "ACCEPTED"})
        return httpx.Response(201, json=store[key][1])

    def __call__(self, request):
        with self.lock:
            path = request.url.path
            if path == "/v1/session":
                self.advance()
                return httpx.Response(200, json=self.session())
            if path == "/v1/bars":
                limit = int(request.url.params.get("limit", 750))
                return httpx.Response(200, content=json.dumps(self.snapshot(limit)).encode(),
                                      headers={"Content-Type": "application/json"})
            body = json.loads(request.content)
            if path == "/v1/predictions":
                return self.accept(self.predictions, body["event_id"], body,
                                   self.phase == "OPEN" and body["event_id"] == self.event_id())
            if path == "/v1/agent-events":
                return self.accept(self.evidence, body["evidence_id"], body)
            return httpx.Response(404, json={"error_code": "NOT_FOUND", "message": path})

    def client(self):
        return httpx.Client(base_url="http://dataset.local", transport=httpx.MockTransport(self))
