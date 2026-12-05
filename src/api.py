"""FastAPI entry point and operational endpoints."""

import json
import logging
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.logging_config import configure_logging
from src.operations.metrics import API_LATENCY, API_REQUESTS, refresh_model
from src.operations.replay import Replay
from src.operations.store import Store
from src.settings import Settings

logger = logging.getLogger(__name__)
HTTP_METHODS = {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}
CONSOLE = Path(__file__).with_name("console.html")
CONNECT_LOCK = Lock()


def database_ready(path: Path) -> bool:
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=1)) as connection:
            connection.execute("PRAGMA schema_version").fetchone()
        return True
    except sqlite3.Error:
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    app.state.settings = settings
    app.state.database_path = settings.evidence_path / "state.sqlite3"
    store = Store(app.state.database_path)
    app.state.store = store
    app.state.replay = None
    try:
        store.initialize()
    except (OSError, sqlite3.Error):
        if settings.data_mode == "replay":
            raise
        logger.warning("SQLite initialization failed")
    else:
        if refresh_model(settings.evidence_path) is not None:
            try:
                manifest = json.loads((settings.evidence_path / "model-manifest.json").read_bytes())
                store.sync_model(manifest, promoted=True)
            except (OSError, ValueError, KeyError):
                logger.warning("Serving model changed during registry initialization")
        if settings.data_mode == "replay":
            app.state.replay = Replay(settings, store)
            app.state.replay.start()
    logger.info("API started in %s mode", settings.data_mode)
    try:
        yield
    finally:
        if app.state.replay:
            app.state.replay.close()


app = FastAPI(title="NVDA Market Intelligence", lifespan=lifespan)


@app.middleware("http")
async def observe_request(request: Request, call_next):
    started = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "unmatched")
        if route != "/metrics":
            method = request.method if request.method in HTTP_METHODS else "OTHER"
            API_REQUESTS.labels(route, method, status).inc()
            API_LATENCY.labels(route, method).observe(perf_counter() - started)


class Connection(BaseModel):
    market_api_url: str
    market_api_token: str
    session_id: str
    roll_no: str = ""


@app.get("/", include_in_schema=False)
def console():
    return HTMLResponse(CONSOLE.read_text(encoding="utf-8"))


@app.get("/connection")
def connection(request: Request):
    """Current replay connection; the token is never returned."""
    settings, running = request.app.state.settings, request.app.state.replay is not None
    return {"connected": running, "data_mode": settings.data_mode, "roll_no": settings.roll_no,
            "session_id": settings.session_id, "market_api_url": settings.market_api_url or None}


@app.post("/connect", status_code=201)
def connect(body: Connection, request: Request):
    """Start the replay listener against a live market API entered at runtime.

    Only connection settings change; decision criteria stay the frozen Policy() defaults.
    One connection per process: a running listener is never replaced.
    """
    state = request.app.state
    with CONNECT_LOCK:
        if state.replay is not None:
            raise HTTPException(409, "A replay listener is already running")
        env = {**os.environ, "DATA_MODE": "replay", "MARKET_API_URL": body.market_api_url,
               "MARKET_API_TOKEN": body.market_api_token, "SESSION_ID": body.session_id,
               "ROLL_NO": body.roll_no.strip() or state.settings.roll_no}
        try:
            settings = Settings.from_env(env)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        state.settings = settings
        state.replay = Replay(settings, state.store)
        state.replay.start()
    logger.info("Replay listener connected for session %s", settings.session_id)
    return connection(request)


@app.get("/performance")
def performance(request: Request):
    state = request.app.state
    return state.store.performance(state.settings.session_id, state.settings.roll_no)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "roll_no": request.app.state.settings.roll_no}


@app.get("/ready")
def ready(request: Request):
    version = refresh_model(request.app.state.settings.evidence_path)
    available = database_ready(request.app.state.database_path) and version is not None
    return JSONResponse({"ready": available, "model_version": version},
                        status_code=200 if available else 503)


@app.get("/metrics", include_in_schema=False)
def metrics(request: Request):
    refresh_model(request.app.state.settings.evidence_path)
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.get("/prediction/latest")
def latest_prediction(request: Request):
    state = request.app.state
    row = state.store.latest(state.settings.session_id, state.settings.roll_no)
    if row is None:
        raise HTTPException(404, "No prediction has been attempted")
    return json.loads(row["payload"])


@app.get("/model")
def model_information(request: Request):
    root = request.app.state.settings.evidence_path
    if refresh_model(root) is None:
        raise HTTPException(404, "No serving model")
    try:
        manifest = json.loads((root / "model-manifest.json").read_bytes())
    except (OSError, ValueError):
        raise HTTPException(404, "No serving model") from None
    return manifest


@app.get("/agent/status")
def agent_status(request: Request):
    state = request.app.state
    settings = state.settings
    events = state.store.events(settings.session_id, settings.roll_no, limit=100)
    latest = state.store.latest(settings.session_id, settings.roll_no)
    last_event = next((entry["event_id"] for entry in events if entry["event_id"]), None)
    drift = next((entry["outcome"] for entry in events if entry["action"] == "DRIFT_CHECK"), None)
    return {
        "roll_no": settings.roll_no,
        "last_event_id": last_event or (latest["event_id"] if latest else None),
        "state": state.replay.state if state.replay else "OFFLINE",
        "last_action": events[0]["action"] if events else None,
        "model_version": refresh_model(settings.evidence_path),
        "drift_detected": None if drift is None else drift == "DETECTED",
        "last_receipt_id": state.store.last_receipt(settings.session_id, settings.roll_no),
    }


@app.get("/agent/events")
def agent_events(request: Request, limit: int = Query(100, ge=1, le=500)):
    state = request.app.state
    return state.store.events(state.settings.session_id, state.settings.roll_no, limit)
