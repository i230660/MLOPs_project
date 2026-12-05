"""FastAPI entry point and operational endpoints."""

import logging
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.logging_config import configure_logging
from src.operations.metrics import API_LATENCY, API_REQUESTS, refresh_model
from src.settings import Settings

logger = logging.getLogger(__name__)
HTTP_METHODS = {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}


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
    try:
        settings.evidence_path.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(app.state.database_path, timeout=2)) as connection:
            connection.execute("PRAGMA journal_mode=WAL").fetchone()
            connection.execute("PRAGMA user_version").fetchone()
    except (OSError, sqlite3.Error):
        logger.warning("SQLite initialization failed")
    logger.info("API started in %s mode", settings.data_mode)
    yield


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
