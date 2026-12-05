"""Outbound client for the instructor's replay protocol."""

import json
import logging
import math
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from threading import Event, Thread
from time import monotonic

import httpx

from src.data.features import build_dataset, training_arrays
from src.data.ingestion import clean, iso_date, read_records
from src.ml.drift import complete_rows, rolling_brier
from src.model import canonical, digest, load_incumbent, write_atomic
from src.operations.agent import decide
from src.operations.metrics import (BRIER, PREDICTION_LATENCY, SUBMISSION_FAILURES,
                                    VALIDATION_FAILURES, record_accepted_prediction)
from src.operations.retraining import handle_retraining
from src.policy import Policy

logger = logging.getLogger(__name__)
ABSTENTIONS = {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}


def instant(value):
    value = datetime.fromisoformat(value)
    if value.utcoffset() != timedelta(0):
        raise ValueError("Expected UTC timestamp")
    return value


def now():
    return datetime.now(timezone.utc)


def retry_delay(response):
    if response is None:
        return 1
    value = response.headers.get("Retry-After", "")
    try:
        seconds = float(value)
        if math.isfinite(seconds):
            return max(1, seconds)
    except ValueError:
        pass
    try:
        return max(1, (parsedate_to_datetime(value) - now()).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return 1


def snapshot_hash(bars):
    def date_key(bar):
        return str(bar.get("date", "")) if isinstance(bar, dict) else ""

    return digest(canonical(sorted(bars, key=date_key) if isinstance(bars, list) else bars))


def prediction_payload(settings, session, decision, manifest, sha):
    status, reason = decision["status"], decision["reason_code"]
    probability = decision["probability_up"] if status == "PREDICTED" else None
    if status == "PREDICTED":
        if not manifest or probability is None or not 0 <= probability <= 1 or not sha:
            raise ValueError("Missing or invalid forecast provenance")
        reason = "OK"
    elif status != "ABSTAINED" or reason not in ABSTENTIONS:
        raise ValueError("Invalid prediction status or abstention")
    if sha is None and reason != "INVALID_DATA":
        raise ValueError("Missing input snapshot hash")
    provenance = {field: manifest[field] if manifest else None
                  for field in ("model_version", "model_sha256", "trained_through")}
    return dict(schema_version="1.0", roll_no=settings.roll_no, session_id=session["session_id"],
                event_id=session["event_id"], symbol="NVDA", as_of=session["as_of"],
                target_date=session["next_session"], status=status, probability_up=probability,
                direction=None if probability is None else "UP" if probability > .5 else "DOWN",
                **provenance, data_sha256=sha, drift_detected=bool(decision.get("retrain")),
                reason_code=reason)


def post(client, path, body, timeout):
    if len(body) > 65536 and path == "/v1/agent-events":
        return None, None, "Evidence exceeds 64 KiB", True, 0
    try:
        response = client.post(path, content=body, headers={"Content-Type": "application/json"},
                               timeout=min(5, max(.05, timeout)))
    except httpx.RequestError as exc:
        return None, None, type(exc).__name__, False, 1
    status = response.status_code
    if status in (200, 201):
        try:
            receipt = response.json()
            if receipt["status"] != "ACCEPTED" or not isinstance(receipt["receipt_id"], str) or not receipt["receipt_id"]:
                raise ValueError("Invalid receipt")
            instant(receipt["accepted_at"])
            return status, receipt, None, True, 0
        except (ValueError, TypeError, KeyError):
            return status, None, "Invalid receipt", False, 1
    transient = status in (408, 429) or status >= 500
    return status, None, f"HTTP {status}", not transient, retry_delay(response)


class Replay:
    def __init__(self, settings, store, client=None, policy=None):
        self.settings = settings
        self.store = store
        self.policy = policy or Policy()  # frozen defaults; never read from the environment
        self.warmed = False
        self.stop = Event()
        self.threads = []
        self.client = client or httpx.Client(base_url=settings.market_api_url, timeout=5,
                                            headers={"Authorization": f"Bearer {settings.market_api_token}"})
        self.owns_client = client is None
        self.session_id = settings.session_id
        self.roll_no = settings.roll_no
        self.state = "WAITING"
        self.cutoff = None

    def event(self, event, action, outcome, model=None, details=None, job=None):
        return self.store.event(self.session_id, self.roll_no, event, action, outcome, model, details, job)

    def get(self, path, **kwargs):
        response = self.client.get(path, **kwargs)
        response.raise_for_status()
        return response

    def session(self):
        session = self.get("/v1/session").json()
        if (session["session_id"], session["symbol"], session["mode"]) != (self.session_id, "NVDA", "REPLAY"):
            raise ValueError("Invalid session identity")
        if session["phase"] not in {"WAITING", "OPEN", "CLOSED", "FINISHED"}:
            raise ValueError("Invalid phase")
        if session["phase"] == "OPEN":
            if not isinstance(session["event_id"], str) or not session["event_id"]:
                raise ValueError("Missing active event")
            if iso_date(session["next_session"]) <= iso_date(session["as_of"]):
                raise ValueError("Invalid target date")
            instant(session["deadline_utc"])
        if session.get("evidence_deadline_utc"):
            self.cutoff = instant(session["evidence_deadline_utc"])
        poll = session.get("poll_seconds")
        delay = float(poll) if poll is not None else self.settings.poll_seconds
        if not math.isfinite(delay) or delay <= 0:
            delay = self.settings.poll_seconds
        return session, delay

    def bars(self, session):
        response = self.get("/v1/bars", params={"limit": self.settings.bars_limit})
        raw_sha = digest(response.content)
        path = self.settings.evidence_path / "snapshots" / f"{raw_sha}.json"
        if not path.exists():
            write_atomic(path, response.content)
        snapshot = response.json()
        if any(snapshot[k] != session[k] for k in ("session_id", "event_id", "as_of")):
            raise ValueError("Snapshot changed while polling")
        self.event(session["event_id"], "FETCH", "OK", details={"snapshot": f"snapshots/{raw_sha}.json"})
        return snapshot["bars"]

    def submit(self, row, deadline, retry=True):
        if row["receipt"] or row["terminal"] or (row["retry_at"] and now() < instant(row["retry_at"])):
            return
        event_id = row["event_id"]
        payload = json.loads(row["payload"])
        while not self.stop.is_set():
            seconds = (deadline - now()).total_seconds()
            if retry and seconds <= 0:
                return
            self.store.mark_sending(row)
            status, receipt, error, terminal, delay = post(
                self.client, "/v1/predictions", row["payload"], seconds if retry else 5
            )
            retry_at = None if terminal else (now() + timedelta(seconds=delay)).isoformat()
            first = self.store.attempt_prediction(row, status, receipt, error, terminal, retry_at)
            if first:
                record_accepted_prediction(payload)
            if not receipt:
                SUBMISSION_FAILURES.inc()
            self.event(event_id, "SUBMIT", "ACCEPTED" if receipt else "FAILED", payload["model_version"],
                       {"http_status": status, "receipt_id": receipt and receipt["receipt_id"], "error": error})
            self.store.export()
            if terminal or not retry or delay >= (deadline - now()).total_seconds():
                return
            self.stop.wait(delay)

    def open_event(self, session):
        started = monotonic()
        event = session["event_id"]
        deadline = instant(session["deadline_utc"])
        previous = self.store.prediction((self.session_id, self.roll_no, event))
        if previous:
            if previous["attempted"] or previous["sending"]:
                self.submit(previous, deadline, retry=now() < deadline)
            else:
                self.submit(previous, deadline)
            return
        if now() >= deadline:
            return

        bars = self.bars(session)
        try:
            sha = snapshot_hash(bars)
        except (TypeError, ValueError, OverflowError):
            sha = None
        incumbent = load_incumbent(self.settings.evidence_path)
        if incumbent and incumbent[1]["trained_through"] > session["as_of"]:
            incumbent = None
        manifest = incumbent[1] if incumbent else None
        version = manifest["model_version"] if manifest else None
        if manifest:
            self.store.sync_model(manifest, promoted=True)
        source_close = None
        if sha is None or not isinstance(bars, list) or not 1 <= len(bars) <= 1500:
            VALIDATION_FAILURES.inc()
            self.event(event, "VALIDATE", "FAILED", version,
                       {"reason": "Snapshot is not a canonical array of 1-1500 bars"})
            decision = dict(status="ABSTAINED", reason_code="INVALID_DATA", probability_up=None)
            rows = None
        else:
            # The snapshot is authoritative for the dates it covers; older history is in the store.
            self.store.upsert_bars(bars, f"replay:{event}")
            records = self.store.bar_records(session["as_of"])
            closes = self.settle(records)
            source_close = closes.get(session["as_of"])
            decision, rows = decide(records, incumbent, self.store.history(self.session_id, self.roll_no),
                                    self.policy, self.session_id, as_of=session["as_of"])
            _, bad = clean(bars, "snapshot")
            outcome = "FAILED" if decision["reason_code"] == "INVALID_DATA" else "QUARANTINED" if bad else "OK"
            if outcome != "OK":
                VALIDATION_FAILURES.inc()
            self.event(event, "VALIDATE", outcome, version, {
                "snapshot_rows": len(bars), "quarantined": len(bad), "rows": bad[-20:],
                "rule": f"INVALID_DATA if the as_of bar or any of the last 21 sessions is invalid, "
                        f"or under {self.policy.min_valid_share:.0%} of the last "
                        f"{self.policy.psi_monitor_rows} sessions are valid"})
        detected = bool(decision.get("retrain"))
        episode = self.episode(event, version, decision) if detected else None
        drift = {"psi": decision.get("psi"), "brier": decision.get("brier"),
                 "psi_threshold": self.policy.psi_retrain, "psi_severe": self.policy.psi_severe,
                 "brier_skill_z": self.policy.brier_skill_z, "brier_max_excess": self.policy.brier_max_excess,
                 "brier_severe": self.policy.brier_severe, "psi_window": self.policy.psi_monitor_rows,
                 "brier_window": self.policy.brier_window, "triggers": decision.get("triggers", []),
                 "episode": episode}
        trace = self.event(event, "DRIFT_CHECK", "DETECTED" if detected else (
            "CLEAR" if drift["psi"] is not None else "NOT_EVALUATED"), version, drift)
        payload = prediction_payload(self.settings, session, decision, manifest, sha)
        row = self.store.reserve(payload, session["deadline_utc"], source_close)
        blocked = self.store.blocked_retrain(self.session_id, self.roll_no)
        request = detected and episode["new_alert"]
        if rows and detected and not request:
            # Ongoing episode: retry only after retrain_cooldown new labels and with nothing queued.
            _, _, labelled = training_arrays(rows)
            last = self.store.last_training_cutoff(self.session_id, self.roll_no)
            fresh = len(labelled) if last is None else sum(d > last for d in labelled)
            request = (fresh >= self.policy.retrain_cooldown
                       and not self.store.pending_training(self.session_id, self.roll_no))
        if rows and (request or blocked):
            training_rows = rows  # store history through as_of, quarantined rows left as gaps
            _, y, dates = training_arrays(training_rows)
            ready = (len(complete_rows(training_rows)) >= self.policy.psi_reference_rows
                     and len(y) >= max(self.policy.retrain_min_labelled, self.policy.holdout_rows + 2))
            new_alert = not request or episode["new_alert"]  # a blocked request resumes as new
            trigger = trace["evidence_id"] if request else blocked["details"]["trigger_evidence_id"]
            details = {"trigger_evidence_id": trigger,
                       "data_sha256": digest(json.dumps(records, sort_keys=True, default=str).encode()),
                       "label_cutoff": next((r["target_date"] for r in reversed(training_rows)
                                             if dates and r["date"] == dates[-1]), None)}
            if episode:
                details["episode_start_event_id"] = episode["start_event_id"]
            job = {"event": event, "decision": dict(decision, retrain=True, new_alert=new_alert),
                   "rows": training_rows} if ready else None
            self.event(event, "RETRAIN_REQUESTED", "QUEUED" if ready else "BLOCKED", version, details, job)
        self.event(event, "PREDICT" if payload["status"] == "PREDICTED" else "ABSTAIN",
                   payload["reason_code"], version)
        self.submit(row, deadline)
        PREDICTION_LATENCY.observe(monotonic() - started)

    def episode(self, event, version, decision):
        """A drift episode is a run of DETECTED checks under one serving model; it ends at a
        CLEAR check or a model change (checks on invalid data neither extend nor end it).
        Its first check is a new actionable alert, and so is its first severe check."""
        prev = self.store.last_event(self.session_id, self.roll_no, "DRIFT_CHECK", "NOT_EVALUATED")
        last = (prev or {}).get("details", {}).get("episode")
        if not last or prev["outcome"] != "DETECTED" or prev["model_version"] != version:
            return {"start_event_id": event, "new_alert": True, "severe": decision["severe"]}
        return {"start_event_id": last["start_event_id"],
                "new_alert": decision["severe"] and not last["severe"],
                "severe": last["severe"] or decision["severe"]}

    def prepare(self):
        """Load development history into the bar store (never over replay bars)."""
        path = self.settings.dataset_path
        try:
            self.store.seed_bars(read_records(path), f"offline:{path.name}")
        except (OSError, ValueError) as exc:
            self.event(None, "ERROR", "DATASET_UNAVAILABLE", details={"path": str(path), "reason": str(exc)})
        self.ensure_model()

    def warm_up(self, session):
        """WAITING: keep the warm-up snapshot once, then make sure a model will serve."""
        if not self.warmed:
            bars = self.bars(session)
            if isinstance(bars, list) and bars:
                self.store.upsert_bars(bars, "replay:warm-up")
            self.warmed = True
        self.ensure_model()

    def ensure_model(self):
        """Queue one bootstrap training run if no model serves and none was ever requested."""
        if load_incumbent(self.settings.evidence_path) or self.store.training_requested():
            return
        rows = build_dataset(clean(self.store.bar_records(), "store")[0])
        if not rows:
            return
        decision = {"retrain": True, "date": rows[-1]["date"], "triggers": ["BOOTSTRAP"], "severe": False}
        self.event(None, "RETRAIN_REQUESTED", "QUEUED", None,
                   {"trigger": "BOOTSTRAP", "label_cutoff": rows[-1]["date"]},
                   {"event": None, "decision": decision, "rows": rows})

    def settle(self, records):
        """Mature earlier forecasts from current valid closes; refresh performance.json."""
        closes = {b["date"]: b["close"] for b in clean(records, "store")[0] if math.isfinite(b["close"])}
        self.store.settle(self.session_id, self.roll_no, closes)
        write_atomic(self.settings.evidence_path / "performance.json",
                     canonical(self.store.performance(self.session_id, self.roll_no)))
        return closes

    def tick(self):
        session, delay = self.session()
        self.state = session["phase"]
        event = session["event_id"]
        if self.state == "OPEN":
            try:
                self.open_event(session)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429 or exc.response.status_code >= 500:
                    return retry_delay(exc.response)
                raise
        elif self.state == "WAITING":
            self.warm_up(session)
        elif self.state == "FINISHED":
            try:
                bars = self.bars(session)
                if not isinstance(bars, list) or not bars:
                    raise ValueError("Invalid final snapshot")
                self.store.upsert_bars(bars, "replay:final")
                self.settle(self.store.bar_records(session["as_of"]))
                incumbent = load_incumbent(self.settings.evidence_path)
                if incumbent:
                    brier = rolling_brier(
                        [p for p in self.store.history(self.session_id, self.roll_no)
                         if p["model_version"] == incumbent[1]["model_version"]],
                        [], self.policy, incumbent[0]["reference"]["validation_brier"],
                    )
                    BRIER.set(float("nan") if brier["value"] is None else brier["value"])
            except (ValueError, TypeError) as exc:
                self.event(event, "VALIDATE", "FAILED", details={"reason": str(exc)})
            self.cutoff = self.cutoff or now() + timedelta(minutes=10)
        if self.state != "WAITING":
            for row in self.store.unsettled(self.session_id, self.roll_no,
                                            event if self.state == "OPEN" else None)[:1]:
                self.submit(row, now(), retry=False)
        self.store.export()
        return delay

    def poll(self):
        while not self.stop.is_set():
            delay = self.settings.poll_seconds
            try:
                delay = self.tick()
                if self.state == "FINISHED":
                    return
            except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    delay = max(delay, retry_delay(exc.response))
                self.event(None, "ERROR", type(exc).__name__)
                logger.warning("Replay poll failed: %s", type(exc).__name__)
            self.stop.wait(delay)

    def deliver_evidence(self):
        while not self.stop.is_set():
            remaining = (self.cutoff - now()).total_seconds() if self.cutoff else 5
            if remaining <= 0:
                return
            delay = self.deliver_once(remaining)
            self.stop.wait(.5 if delay is None else delay)

    def deliver_once(self, remaining=5):
        """Send the oldest undelivered evidence envelope; None when nothing is pending."""
        pending = self.store.events(self.session_id, self.roll_no, limit=1, pending=True)
        if not pending:
            return None
        status, receipt, error, terminal, delay = post(
            self.client, "/v1/agent-events", canonical(pending[0]), remaining)
        self.store.attempt_evidence(pending[0], status, receipt, error, terminal)
        self.store.export()
        return delay

    def train(self):
        while not self.stop.is_set():
            if not self.train_once():
                self.stop.wait(.5)

    def train_once(self):
        """Run the oldest queued training job; False when none is queued."""
        pending = self.store.pending_training(self.session_id, self.roll_no)
        if pending is None:
            return False
        job = json.loads(pending["job"])
        event = job["event"]
        state = {"last_attempt_labelled_through": self.store.last_training_cutoff(self.session_id, self.roll_no)}
        self.event(event, "TRAIN", "STARTED", details={"trigger_evidence_id": pending["evidence_id"]})
        try:
            result = handle_retraining(job["decision"], job["rows"], state,
                                       self.settings.evidence_path, self.policy)
        except Exception as exc:
            result = {"outcome": "failed", "reason": type(exc).__name__}
        outcome = result["outcome"]
        self.event(event, "TRAIN", outcome.upper(), result.get("candidate"), result)
        if "gate" in result:
            self.event(event, "QUALITY_CHECK", "PASS" if outcome == "promoted" else "FAIL",
                       result.get("candidate"), result["gate"])
            path = self.settings.evidence_path / "candidates" / f"{result['candidate_sha256']}.json"
            manifest = json.loads(path.read_bytes())
            self.store.sync_model(manifest, promoted=outcome == "promoted")
            serving = load_incumbent(self.settings.evidence_path)
            self.event(event, "PROMOTE" if outcome == "promoted" else "REJECT", outcome.upper(),
                       manifest["model_version"], {
                           "old_model_version": result["incumbent"], "new_model_version": manifest["model_version"],
                           "model_sha256": manifest["model_sha256"],
                           "serving_model_version": serving and serving[1]["model_version"]})
        self.store.finish_training(pending["evidence_id"], dict(result, **state))
        self.store.export()
        return True

    def start(self):
        self.prepare()
        for target in (self.poll, self.deliver_evidence, self.train):
            thread = Thread(target=target, name=f"nvda-{target.__name__}", daemon=True)
            thread.start()
            self.threads.append(thread)

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=6)
        if self.owns_client:
            self.client.close()
