import json
import time
from dataclasses import replace
from datetime import date, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.operations import replay
from src.operations.store import Store, utc_now
from src.settings import Settings


def setup_replay(tmp_path, handler):
    settings = replace(Settings.from_env({"ROLL_NO": "0012"}), session_id="demo",
                       evidence_path=tmp_path)
    store = Store(tmp_path / "state.sqlite3")
    store.initialize()
    client = httpx.Client(base_url="https://replay.test", transport=httpx.MockTransport(handler))
    worker = replay.Replay(settings, store, client)
    session = dict(session_id="demo", symbol="NVDA", mode="REPLAY", phase="OPEN",
                   as_of="2025-03-07", next_session="2025-03-10", event_id="first",
                   deadline_utc=(replay.now() + timedelta(seconds=60)).isoformat(), poll_seconds=7)
    bars = [dict(date=session["as_of"], open=100, high=102, low=99, close=101, volume=0)]
    return worker, session, bars


def receipt():
    return {"status": "ACCEPTED", "receipt_id": "original", "accepted_at": utc_now()}


def test_same_payload_persisted_before_post_and_recovers_after_restart(tmp_path, monkeypatch):
    posted = []
    clock = replay.now()
    monkeypatch.setattr(replay, "now", lambda: clock)

    def handle(request):
        if request.url.path == "/v1/session":
            return httpx.Response(200, json=session)
        if request.url.path == "/v1/bars":
            assert request.url.params["limit"] == "750"
            return httpx.Response(200, json={**{k: session[k] for k in ("session_id", "event_id", "as_of")},
                                             "bars": bars})
        assert request.url.path == "/v1/predictions"
        saved = worker.store.prediction(("demo", "0012", "first"))
        assert request.content == saved["payload"]
        posted.append(request.content)
        if len(posted) == 1:
            raise httpx.ReadTimeout("Lost response", request=request)
        return httpx.Response(200, json=receipt())

    worker, session, bars = setup_replay(tmp_path, handle)
    # Simulate a short window so the first attempt is durable without an in-tick retry.
    session["deadline_utc"] = (replay.now() + timedelta(milliseconds=700)).isoformat()
    assert worker.tick() == 7
    assert worker.store.prediction(("demo", "0012", "first"))["receipt"] is None
    clock += timedelta(seconds=2)
    session["deadline_utc"] = (replay.now() + timedelta(seconds=30)).isoformat()
    worker = replay.Replay(worker.settings, Store(worker.store.path), worker.client)
    assert worker.tick() == 7
    worker.tick()
    assert posted == [posted[0], posted[0]]
    payload = json.loads(posted[0])
    assert payload["data_sha256"] == replay.snapshot_hash(bars)
    assert payload["target_date"] == "2025-03-10"
    assert payload["reason_code"] == "INSUFFICIENT_DATA"
    saved_receipt = json.loads(worker.store.prediction(("demo", "0012", "first"))["receipt"])
    assert saved_receipt["receipt_id"] == "original"
    assert saved_receipt["status"] == "ACCEPTED"
    attempts = [json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text().splitlines()]
    assert [attempt["attempt_no"] for attempt in attempts] == [1, 2]


def test_snapshot_identity_and_invalid_bars(tmp_path):
    sent = []

    def handle(request):
        if request.url.path == "/v1/session":
            return httpx.Response(200, json=session)
        if request.url.path == "/v1/bars":
            return httpx.Response(200, json=dict(session_id="demo", event_id=snapshot_event,
                                                 as_of=session["as_of"], bars=bars))
        sent.append(json.loads(request.content))
        return httpx.Response(201, json=receipt())

    worker, session, bars = setup_replay(tmp_path, handle)
    snapshot_event = "different"
    with pytest.raises(ValueError, match="Snapshot changed"):
        worker.tick()
    assert not sent
    snapshot_event = "first"
    bars[0]["volume"] = -1
    worker.tick()
    assert sent[0]["reason_code"] == "INVALID_DATA"
    assert sent[0]["direction"] is None
    assert len(list((tmp_path / "snapshots").glob("*.json"))) == 2


@pytest.mark.parametrize(("p", "expected"), [(0, "DOWN"), (.5, "DOWN"), (.5001, "UP"), (1, "UP")])
def test_prediction_envelope_uses_exact_fields(tmp_path, p, expected):
    worker, session, bars = setup_replay(tmp_path, lambda _: None)
    manifest = dict(model_version="v1", model_sha256="a" * 64, trained_through="2025-03-06")
    payload = replay.prediction_payload(worker.settings, session,
        dict(status="PREDICTED", probability_up=p, reason_code=None), manifest, replay.snapshot_hash(bars))
    assert payload == dict(schema_version="1.0", roll_no="0012", session_id="demo", event_id="first",
                           symbol="NVDA", as_of="2025-03-07", target_date="2025-03-10",
                           status="PREDICTED", probability_up=p, direction=expected, **manifest,
                           data_sha256=replay.snapshot_hash(bars), drift_detected=False, reason_code="OK")


def test_local_routes_read_persisted_state(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.setenv("ROLL_NO", "0012")
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path))
    with TestClient(app) as client:
        assert client.get("/prediction/latest").status_code == 404
        assert client.get("/agent/events?limit=0").status_code == 422
        store = app.state.store
        payload = dict(session_id="", roll_no="0012", event_id="first", status="ABSTAINED")
        row = store.reserve(payload, utc_now(), None)
        assert store.reserve(dict(payload, status="PREDICTED"), utc_now(), None)["payload"] == row["payload"]
        store.attempt_prediction(row, 201, receipt(), None, True)
        evidence = store.event("", "0012", "first", "DRIFT_CHECK", "DETECTED")
        store.attempt_evidence(evidence, 201, receipt(), None, True)
    with TestClient(app) as client:
        assert client.get("/prediction/latest").json() == payload
        assert client.get("/agent/events").json() == [evidence]
        assert client.get("/agent/status").json() == {
            "roll_no": "0012", "last_event_id": "first", "state": "OFFLINE",
            "last_action": "DRIFT_CHECK", "model_version": None, "drift_detected": True,
            "last_receipt_id": "original",
        }


def test_evidence_retries_identical_envelope_and_persists_receipt(tmp_path, monkeypatch):
    posted = []

    def handle(request):
        assert request.url.path == "/v1/agent-events"
        posted.append(request.content)
        if len(posted) == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        worker.stop.set()
        return httpx.Response(201, json=receipt())

    worker, session, _ = setup_replay(tmp_path, handle)
    delays = []
    monkeypatch.setattr(worker.stop, "wait", delays.append)
    envelope = worker.event(session["event_id"], "DRIFT_CHECK", "CLEAR", details={"threshold": .2})
    worker.deliver_evidence()
    assert delays[0] == 2
    assert posted == [replay.canonical(envelope)] * 2
    reopened = Store(worker.store.path)
    assert not reopened.events("demo", "0012", pending=True)
    with reopened.connect() as conn:
        row = conn.execute("SELECT receipt FROM agent_receipts").fetchone()
        assert json.loads(row["receipt"])["receipt_id"] == "original"


def test_outcomes_mature_on_the_supplied_target_date(tmp_path):
    worker, session, bars = setup_replay(tmp_path, lambda _: None)
    manifest = dict(model_version="v1", model_sha256="a" * 64, trained_through="2025-03-06")
    payload = replay.prediction_payload(worker.settings, session,
        dict(status="PREDICTED", probability_up=.5, reason_code=None), manifest, replay.snapshot_hash(bars))
    row = worker.store.reserve(payload, session["deadline_utc"], source_close=101)
    worker.store.attempt_prediction(row, 201, receipt(), None, True)
    worker.store.settle("demo", "0012", {"2025-03-08": 110, "2025-03-11": 110})
    assert worker.store.history("demo", "0012") == []
    worker.store.settle("demo", "0012", {"2025-03-10": 101})
    assert worker.store.history("demo", "0012")[0]["truth"] == 0


def test_replay_listener_starts_with_fastapi(monkeypatch, tmp_path):
    from threading import Event

    accepted = Event()
    deadline = (replay.now() + timedelta(seconds=15)).isoformat()
    session = dict(session_id="demo", symbol="NVDA", mode="REPLAY", phase="OPEN",
                   as_of="2025-03-07", next_session="2025-03-10", event_id="first",
                   deadline_utc=deadline, poll_seconds=.05)

    def handle(request):
        assert request.headers["authorization"] == "Bearer test-token"
        if request.url.path == "/v1/session":
            return httpx.Response(200, json=session)
        if request.url.path == "/v1/bars":
            return httpx.Response(200, json={**{k: session[k] for k in ("session_id", "event_id", "as_of")},
                "bars": [dict(date=session["as_of"], open=100, high=102, low=99, close=101, volume=0)]})
        if request.url.path == "/v1/predictions":
            accepted.set()
        return httpx.Response(201, json=receipt())

    with httpx.Client(base_url="https://replay.test", transport=httpx.MockTransport(handle),
                      headers={"Authorization": "Bearer test-token"}) as outbound:
        monkeypatch.setattr("src.api.Replay", lambda settings, store: replay.Replay(settings, store, outbound))
        for name, value in dict(DATA_MODE="replay", ROLL_NO="0012", SESSION_ID="demo",
                                MARKET_API_URL="https://replay.test", MARKET_API_TOKEN="test-token",
                                EVIDENCE_PATH=str(tmp_path)).items():
            monkeypatch.setenv(name, value)
        with TestClient(app):
            assert accepted.wait(10)
        assert Store(tmp_path / "state.sqlite3").last_receipt("demo", "0012") == "original"


# --- full contract replay against a stateful mock of the instructor API ---------------

import copy  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402

from prometheus_client import REGISTRY  # noqa: E402

from src.model import load_incumbent  # noqa: E402
from src.policy import Policy  # noqa: E402
from tests.test_agent import Constant, install, market, rows_of  # noqa: E402

TOKEN = "test-token"


class Central:
    """Instructor API v1/v2 contract: sessions, bars, idempotent predictions and evidence."""

    def __init__(self, bars, first):
        self.bars, self.first = bars, first   # bars[:first] is development history
        self.phase, self.index = "WAITING", None
        self.predictions, self.evidence, self.posts = {}, {}, []
        self.faults = {"/v1/predictions": [], "/v1/agent-events": []}
        self.malform = None                   # function(bars) -> bars for the current event
        self.served = None
        self.evidence_deadline = None
        self.window = 60                      # seconds each event stays open

    def open(self, index, malform=None):
        self.phase, self.index, self.malform = "OPEN", index, malform

    def finish(self):
        self.phase, self.evidence_deadline = "FINISHED", (replay.now() + timedelta(minutes=10)).isoformat()

    def last(self):
        """Index of the last visible bar."""
        if self.phase == "WAITING":
            return self.first - 1
        return self.first + self.index + (self.phase == "FINISHED")

    def event_id(self):
        return f"evt-{self.index:04d}" if self.phase in ("OPEN", "CLOSED") else None

    def session(self):
        k, active = self.last(), self.phase in ("OPEN", "CLOSED")
        return {"session_id": "demo", "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase,
                "event_id": self.event_id(), "as_of": None if self.phase == "WAITING" else self.bars[k]["date"],
                "next_session": self.bars[k + 1]["date"] if active else None,
                "deadline_utc": (replay.now() + timedelta(seconds=self.window)).isoformat() if active else None,
                "poll_seconds": 1, "evidence_deadline_utc": self.evidence_deadline}

    def snapshot(self):
        k = self.last()
        bars = copy.deepcopy(self.bars[max(0, k - 749):k + 1])
        if self.malform and self.phase == "OPEN":
            bars = self.malform(bars)
        self.served = bars
        s = self.session()
        return {"session_id": "demo", "event_id": s["event_id"], "as_of": s["as_of"], "bars": bars}

    def accept(self, store, key, body, path):
        if store.get(key, (None,))[0] == body:
            return httpx.Response(200, json=store[key][1])       # identical retry: original receipt
        if key in store or (path == "/v1/predictions" and (
                self.phase != "OPEN" or body["event_id"] != self.event_id())):
            return httpx.Response(409, json={"error_code": "CONFLICT", "message": "conflict"})
        store[key] = (body, {"receipt_id": hashlib.md5(repr(key).encode()).hexdigest(),
                             "accepted_at": utc_now(), "status": "ACCEPTED"})
        return httpx.Response(201, json=store[key][1])

    def __call__(self, request):
        if request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"error_code": "AUTH", "message": "bad token"})
        path = request.url.path
        if path == "/v1/session":
            return httpx.Response(200, json=self.session())
        if path == "/v1/bars":  # raw text, so a malformed NaN can be served
            return httpx.Response(200, content=json.dumps(self.snapshot()).encode(),
                                  headers={"Content-Type": "application/json"})
        body = json.loads(request.content)
        self.posts.append((path, body))
        if self.faults[path]:
            fault = self.faults[path].pop(0)
            if fault == "lost":   # server accepts, response never arrives
                self.accept(self.predictions, body["event_id"], body, path)
                raise httpx.ReadTimeout("lost", request=request)
            return httpx.Response(fault, headers={"Retry-After": "0"},
                                  json={"error_code": "E", "message": str(fault)})
        if path == "/v1/predictions":
            return self.accept(self.predictions, body["event_id"], body, path)
        return self.accept(self.evidence, body["evidence_id"], body, path)

    def prediction_posts(self, event):
        return [b for p, b in self.posts if p == "/v1/predictions" and b["event_id"] == event]


@pytest.fixture
def contract(tmp_path):
    bars = market(900)
    first = 880
    dataset = tmp_path / "nvda.csv"
    with open(dataset, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(bars[0]))
        writer.writeheader()
        writer.writerows(bars[:first])
    central = Central(bars, first)
    settings = replace(Settings.from_env({"ROLL_NO": "0012"}), session_id="demo",
                       evidence_path=tmp_path / "evidence", dataset_path=dataset)
    store = Store(settings.evidence_path / "state.sqlite3")
    store.initialize()

    def worker():
        client = httpx.Client(base_url="https://replay.test", transport=httpx.MockTransport(central),
                              headers={"Authorization": f"Bearer {TOKEN}"})
        return replay.Replay(settings, Store(store.path), client)

    return central, worker, settings, rows_of(bars[:first])


def stub_incumbent(settings, rows):
    return install(settings.evidence_path, rows, Constant(0.6), policy=Policy())


def deliver_all(worker):
    while worker.deliver_once() is not None:
        pass


def jsonl(settings, name):
    return [json.loads(line) for line in (settings.evidence_path / name).read_text().splitlines()]


def canonical_hash(bars):
    """The contract's reference serialization, computed independently of src."""
    data = json.dumps(sorted(bars, key=lambda b: b["date"]), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def test_full_replay_session_completes(contract):
    central, worker_for, settings, dev_rows = contract
    incumbent = stub_incumbent(settings, dev_rows)
    worker = worker_for()
    worker.prepare()
    assert worker.tick() == 1 and worker.state == "WAITING"          # warm-up, no decision
    assert not central.prediction_posts(None)

    served = {}
    for index, malform in enumerate([None, lambda b: b[:200] + [dict(b[200], close=None)] + b[201:], None]):
        central.open(index, malform)
        worker.tick()
        worker.tick()                                                  # repeated poll, same event
        served[central.event_id()] = central.served
        central.phase = "CLOSED"
        worker.tick()
    central.finish()
    worker.poll()                                                      # returns once FINISHED
    assert worker.state == "FINISHED" and worker.cutoff is not None
    deliver_all(worker)

    events = [f"evt-{i:04d}" for i in range(3)]
    for event in events:
        [payload] = central.prediction_posts(event)                    # one decision, one POST
        assert central.predictions[event][0] == payload
        assert payload["status"] == "PREDICTED" and payload["reason_code"] == "OK"
        assert payload["data_sha256"] == canonical_hash(served[event])
        assert payload["model_sha256"] == hashlib.sha256(
            (settings.evidence_path / incumbent[1]["model_path"]).read_bytes()).hexdigest()
        assert payload["trained_through"] <= payload["as_of"]
    attempts = jsonl(settings, "predictions.jsonl")
    assert [(a["event_id"], a["attempt_no"], a["http_status"]) for a in attempts] == \
        [(e, 1, 201) for e in events]
    assert all(a["receipt"]["receipt_id"] == central.predictions[a["event_id"]][1]["receipt_id"] for a in attempts)

    local = jsonl(settings, "agent_events.jsonl")
    assert {e["evidence_id"] for e in local} == set(central.evidence)   # all evidence delivered
    drift = [e for e in local if e["action"] == "DRIFT_CHECK"]
    assert [e["event_id"] for e in drift] == events and all("psi" in e["details"] for e in drift)
    validate = {e["event_id"]: e["outcome"] for e in local if e["action"] == "VALIDATE"}
    assert validate == {"evt-0000": "OK", "evt-0001": "QUARANTINED", "evt-0002": "OK"}
    assert len(jsonl(settings, "agent_receipts.jsonl")) == len(local)
    assert "test-token" not in "".join(p.read_text() for p in settings.evidence_path.glob("*.jsonl"))

    history = worker.store.history("demo", "0012")                     # labels settled locally
    truth = {e: int(central.bars[880 + i + 1]["close"] > central.bars[880 + i]["close"])
             for i, e in enumerate(events)}
    assert {h["event_id"]: h["truth"] for h in history} == truth
    performance = json.loads((settings.evidence_path / "performance.json").read_text())
    assert (performance["accepted"], performance["predicted"], performance["settled"]) == (3, 3, 3)
    assert len(list((settings.evidence_path / "snapshots").glob("*.json"))) >= 5  # raw snapshots kept


def test_transient_failures_retry_the_identical_payload(contract):
    central, worker_for, settings, dev_rows = contract
    stub_incumbent(settings, dev_rows)
    worker = worker_for()
    worker.prepare()
    central.faults["/v1/predictions"] = [503, 429]
    failures = REGISTRY.get_sample_value("nvda_submission_failures_total")
    central.open(0)
    worker.tick()
    posts = central.prediction_posts("evt-0000")
    assert len(posts) == 3 and posts[0] == posts[1] == posts[2]
    assert [a["http_status"] for a in jsonl(settings, "predictions.jsonl")] == [503, 429, 201]
    assert REGISTRY.get_sample_value("nvda_submission_failures_total") == failures + 2


@pytest.mark.parametrize("status", [409, 422, 401])
def test_permanent_errors_are_not_retried(contract, status):
    central, worker_for, settings, dev_rows = contract
    stub_incumbent(settings, dev_rows)
    worker = worker_for()
    central.faults["/v1/predictions"] = [status]
    central.open(0)
    worker.tick()
    worker.tick()
    assert len(central.prediction_posts("evt-0000")) == 1
    row = worker.store.prediction(("demo", "0012", "evt-0000"))
    assert row["terminal"] and row["receipt"] is None                  # never marked accepted


def test_lost_response_is_recovered_after_restart_without_a_new_decision(contract, monkeypatch):
    clock = replay.now()
    monkeypatch.setattr(replay, "now", lambda: clock)
    central, worker_for, settings, dev_rows = contract
    stub_incumbent(settings, dev_rows)
    central.faults["/v1/predictions"] = ["lost"]
    central.window = 0.8                                               # no time left to retry in-process
    central.open(0)
    first = worker_for()
    first.tick()
    saved = first.store.prediction(("demo", "0012", "evt-0000"))
    assert saved["receipt"] is None and "evt-0000" in central.predictions

    install(settings.evidence_path, dev_rows, Constant(0.1), policy=Policy())  # new model meanwhile
    central.phase = "CLOSED"
    restarted = worker_for()                                           # restart: identical retry only
    restarted.tick()
    assert len(central.prediction_posts("evt-0000")) == 1                # persisted back-off
    clock += timedelta(seconds=2)
    restarted.tick()
    posts = central.prediction_posts("evt-0000")
    assert len(posts) == 2 and posts[0] == posts[1] and posts[0]["probability_up"] == 0.6
    row = worker_for().store.prediction(("demo", "0012", "evt-0000"))
    assert json.loads(row["receipt"]) == central.predictions["evt-0000"][1]
    assert row["payload"] == saved["payload"]


def test_malformed_latest_bar_abstains_and_unhashable_snapshot_has_null_hash(contract):
    central, worker_for, settings, dev_rows = contract
    stub_incumbent(settings, dev_rows)
    worker = worker_for()
    worker.prepare()
    central.open(0, lambda b: b[:-1] + [dict(b[-1], volume=-5)])
    worker.tick()
    [payload] = central.prediction_posts("evt-0000")
    assert (payload["status"], payload["reason_code"], payload["direction"]) == ("ABSTAINED", "INVALID_DATA", None)
    assert payload["data_sha256"] == canonical_hash(central.served)
    central.open(1, lambda b: b[:-1] + [dict(b[-1], close=float("nan"))])
    worker.tick()
    [payload] = central.prediction_posts("evt-0001")
    assert payload["reason_code"] == "INVALID_DATA" and payload["data_sha256"] is None
    central.open(2)                                                    # clean again: predicts
    worker.tick()
    assert central.prediction_posts("evt-0002")[0]["status"] == "PREDICTED"


def test_model_trained_after_as_of_is_never_used(contract):
    central, worker_for, settings, dev_rows = contract
    future = rows_of(central.bars[:885])
    install(settings.evidence_path, future, Constant(0.6), policy=Policy())
    worker = worker_for()
    worker.prepare()
    central.open(0)
    worker.tick()
    [payload] = central.prediction_posts("evt-0000")
    assert payload["reason_code"] == "MODEL_UNAVAILABLE" and payload["model_sha256"] is None


def test_waiting_bootstraps_a_model_that_then_serves(contract):
    central, worker_for, settings, _ = contract
    worker = worker_for()
    worker.prepare()
    worker.tick()                                                      # WAITING: queue bootstrap
    assert worker.train_once() and not worker.train_once()
    serving = load_incumbent(settings.evidence_path)
    assert serving and serving[1]["trained_through"] == central.bars[879]["date"]
    central.open(0)
    worker.tick()
    [payload] = central.prediction_posts("evt-0000")
    assert payload["status"] == "PREDICTED" and payload["model_version"] == serving[1]["model_version"]
    local = jsonl(settings, "agent_events.jsonl")
    promote = next(e for e in local if e["action"] == "PROMOTE")
    assert promote["details"]["serving_model_version"] == serving[1]["model_version"]
    assert [e["outcome"] for e in local if e["action"] == "QUALITY_CHECK"] == ["PASS"]


def test_evidence_retries_until_cutoff_then_stops(contract):
    central, worker_for, settings, dev_rows = contract
    stub_incumbent(settings, dev_rows)
    worker = worker_for()
    central.open(0)
    worker.tick()
    central.faults["/v1/agent-events"] = [503]
    assert worker.deliver_once() >= 1                                  # transient: kept pending
    deliver_all(worker)
    assert len(central.evidence) == len(jsonl(settings, "agent_events.jsonl"))
    late = worker.event(None, "ERROR", "LATE")
    worker.cutoff = replay.now() - timedelta(seconds=1)
    worker.deliver_evidence()                                          # past cutoff: returns, sends nothing
    assert late["evidence_id"] not in central.evidence
    assert worker.store.events("demo", "0012", pending=True) == [late]


def test_drift_episode_requests_retraining_once_per_new_alert(contract):
    central, worker_for, settings, dev_rows = contract
    stub_incumbent(settings, dev_rows)
    worker = worker_for()
    worker.prepare()
    detect = replace(Policy(), psi_warning=0, psi_retrain=0, psi_severe=99)
    severe = replace(detect, psi_severe=0)
    clear = replace(Policy(), psi_warning=99, psi_retrain=99, psi_severe=99)
    for index, policy in enumerate([detect, detect, severe, severe, clear, detect]):
        worker.policy = policy
        central.open(index)
        worker.tick()
        central.phase = "CLOSED"
        worker.tick()

    local = jsonl(settings, "agent_events.jsonl")
    checks = {e["event_id"]: (e["outcome"], e["details"]["episode"]) for e in local if e["action"] == "DRIFT_CHECK"}
    starts = {event: episode and (episode["start_event_id"], episode["new_alert"])
              for event, (_, episode) in checks.items()}
    assert starts == {"evt-0000": ("evt-0000", True), "evt-0001": ("evt-0000", False),
                      "evt-0002": ("evt-0000", True),                    # escalated to severe
                      "evt-0003": ("evt-0000", False), "evt-0004": None,  # CLEAR ends the episode
                      "evt-0005": ("evt-0005", True)}
    requests = [(e["event_id"], e["outcome"], e["details"]["episode_start_event_id"])
                for e in local if e["action"] == "RETRAIN_REQUESTED"]
    assert requests == [("evt-0000", "QUEUED", "evt-0000"), ("evt-0002", "QUEUED", "evt-0000"),
                        ("evt-0005", "QUEUED", "evt-0005")]


def write_csv(path, bars):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(bars[0]))
        writer.writeheader()
        writer.writerows(bars)


def test_console_runs_a_dataset_url_through_the_full_replay(monkeypatch, tmp_path):
    bars = market(900)
    write_csv(tmp_path / "dev.csv", bars[:880])
    write_csv(tmp_path / "replay.csv", bars[860:])            # overlaps development history
    evidence = tmp_path / "evidence"
    install(evidence, rows_of(bars[:880]), Constant(0.6), policy=Policy())
    for name, value in dict(DATA_MODE="offline", ROLL_NO="0012", EVIDENCE_PATH=str(evidence),
                            DATASET_PATH=str(tmp_path / "dev.csv")).items():
        monkeypatch.setenv(name, value)
    with TestClient(app) as client:
        assert "<dialog" in client.get("/").text
        assert client.get("/connection").json()["connected"] is False
        assert client.post("/connect", json={"url": "not a url"}).status_code == 422
        started = client.post("/connect", json={"url": str(tmp_path / "replay.csv")})
        assert started.status_code == 201
        info = started.json()
        assert (info["source"], info["events_total"]) == ("dataset", 19)  # days 880..898
        assert client.post("/connect", json={"url": str(tmp_path / "replay.csv")}).status_code == 409
        for _ in range(1200):                                   # settled once FINISHED is handled
            performance = client.get("/performance").json()
            if performance["settled"] == 19:
                break
            time.sleep(.05)
        assert client.get("/agent/status").json()["state"] == "FINISHED"
        assert client.get("/connection").json()["events_done"] == 19
        assert (performance["accepted"], performance["predicted"], performance["settled"]) == (19, 19, 19)
        latest = client.get("/prediction/latest").json()
        assert (latest["as_of"], latest["target_date"]) == (bars[898]["date"], bars[899]["date"])
        assert latest["probability_up"] == 0.6 and latest["roll_no"] == "0012"


def test_console_url_that_is_not_a_dataset_needs_env_credentials(monkeypatch, tmp_path):
    monkeypatch.setattr("src.api.load_dataset", lambda url: None)
    for name, value in dict(DATA_MODE="offline", ROLL_NO="0012", EVIDENCE_PATH=str(tmp_path)).items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("MARKET_API_TOKEN", raising=False)
    monkeypatch.delenv("SESSION_ID", raising=False)
    with TestClient(app) as client:
        response = client.post("/connect", json={"url": "https://replay.test/?sig=secret"})
        assert response.status_code == 422 and "MARKET_API_TOKEN" in response.json()["detail"]
        assert "secret" not in response.text and client.get("/connection").json()["connected"] is False


def test_dataset_headers_are_case_insensitive_and_filter_the_symbol_column():
    from src.data.ingestion import parse_dataset
    text = ("date,Open,High,Low,Close,Volume,daily_return,symbol\n"
            "2024-09-26,126.6,127.4,121.6,123.8,302582900,0.004,NVDA\n"
            "2024-09-27,123.7,123.8,119.0,121.2,271009200,-0.021,AMD\n"
            "2024-09-30,118.1,121.3,117.9,,226553700,0.0003,NVDA\n")
    assert parse_dataset(text.encode()) == [
        {"date": "2024-09-26", "open": 126.6, "high": 127.4, "low": 121.6, "close": 123.8, "volume": 302582900},
        {"date": "2024-09-30", "open": 118.1, "high": 121.3, "low": 117.9, "close": None, "volume": 226553700},
    ]                                                   # blank close kept as null for validation
    assert parse_dataset(b"<html>not a dataset</html>") is None


def test_dataset_after_a_long_gap_warms_up_before_scoring():
    from src.operations.simulator import DatasetCentral
    days = [(date(2024, 9, 2) + timedelta(days=i)).isoformat() for i in range(60)]
    records = [dict(date=d, open=1, high=1, low=1, close=1, volume=1) for d in days]
    joined = DatasetCentral(records, "s", history_through="2024-09-01")
    assert (joined.first, joined.total, joined.note) == (0, 59, None)   # continues the history
    gapped = DatasetCentral(records, "s", history_through="2018-02-07")
    assert (gapped.first, gapped.total) == (21, 38) and "warm-up" in gapped.note
    assert gapped.days[gapped.first] == days[21]                       # first scored day
