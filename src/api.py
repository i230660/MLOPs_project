"""FastAPI entry point and operational endpoints."""

import json
import logging
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.data.ingestion import parse_dataset, read_records
from src.logging_config import configure_logging
from src.model import digest
from src.operations.metrics import API_LATENCY, API_REQUESTS, refresh_model
from src.operations.replay import Replay
from src.operations.simulator import DatasetCentral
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
    app.state.central = None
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


class Target(BaseModel):
    url: str  # a dataset (CSV/JSON of daily OHLCV bars) or the live market API base URL


def shown(url):
    """URL without query or fragment, so signed-link secrets never reach logs or the page."""
    parts = urlsplit(url)
    return parts._replace(query="", fragment="").geturl() if parts.scheme else url


def load_dataset(url, limit=50 * 2**20):
    """Records from a dataset URL or a file path in the container; None if not a dataset."""
    if not url.lower().startswith(("http://", "https://")):
        try:
            path = Path(url)
            if path.is_file() and path.stat().st_size <= limit:
                return parse_dataset(path.read_bytes())
        except OSError:
            pass
        raise ValueError("Enter an http(s) URL, or the path of a file the service can read "
                         "(the repository's dataset/ folder is /data in Docker)")
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=30) as response:
            if response.status_code != 200:
                return None
            data = bytearray()
            for chunk in response.iter_bytes():
                data += chunk
                if len(data) > limit:
                    raise ValueError("The dataset is larger than 50 MB")
    except httpx.HTTPError:
        return None
    return parse_dataset(bytes(data))


def dataset_session(state, url, records):
    """Run the dataset through the replay workflow via the in-process API simulator."""
    base = state.settings
    try:
        history_through = max(r["date"] for r in read_records(base.dataset_path))
    except (OSError, ValueError):
        history_through = None
    sha = digest(json.dumps(records, sort_keys=True, default=str).encode())
    root = base.evidence_path
    central = DatasetCentral(records, f"dataset-{sha[:12]}", history_through,
                             ready=lambda: (root / "model-manifest.json").exists())
    state.central = central
    settings = replace(base, data_mode="replay", roll_no=base.roll_no or "local",
                       session_id=central.session_id, market_api_url=shown(url),
                       market_api_token="", poll_seconds=0.05)
    return settings, central.client()


def market_api_session(url):
    """The live instructor API: credentials and session come from the private .env."""
    try:
        return Settings.from_env({**os.environ, "DATA_MODE": "replay", "MARKET_API_URL": url})
    except ValueError as exc:
        raise ValueError(f"{shown(url)} did not return a CSV or JSON dataset of daily bars, so it "
                         f"was treated as the live market API. {exc} (set in .env).") from None


@app.get("/", include_in_schema=False)
def console():
    return HTMLResponse(CONSOLE.read_text(encoding="utf-8"))


@app.get("/connection")
def connection(request: Request):
    """What the listener is connected to; tokens and URL queries are never returned."""
    state = request.app.state
    settings, central = state.settings, state.central
    running = state.replay is not None
    return {"connected": running, "data_mode": settings.data_mode, "roll_no": settings.roll_no,
            "session_id": settings.session_id, "url": shown(settings.market_api_url) or None,
            "source": "dataset" if central else "market_api" if running else None,
            "events_total": central.total if central else None,
            "events_done": central.done if central else None,
            "note": central.note if central else None}


@app.post("/connect", status_code=201)
def connect(body: Target, request: Request):
    """Start the replay listener on the URL entered in the console popup.

    A dataset is replayed day by day through the full workflow by an in-process simulator
    of the instructor API; any other URL is the live market API, with credentials from .env.
    Only the data source changes: decision criteria stay the frozen Policy() defaults.
    One connection per process: a running listener is never replaced.
    """
    state = request.app.state
    url = body.url.strip()
    with CONNECT_LOCK:
        if state.replay is not None:
            raise HTTPException(409, "A replay listener is already running")
        try:
            records = load_dataset(url)
            if records is not None:
                settings, client = dataset_session(state, url, records)
            else:
                settings, client = market_api_session(url), None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        state.settings = settings
        state.replay = Replay(settings, state.store, client=client)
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
