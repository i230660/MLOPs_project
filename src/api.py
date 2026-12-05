"""FastAPI entry point for the project foundation."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from src.logging_config import configure_logging
from src.settings import Settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    app.state.settings = settings
    logger.info("API started in %s mode", settings.data_mode)
    yield


app = FastAPI(title="NVDA Market Intelligence", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "roll_no": request.app.state.settings.roll_no}
