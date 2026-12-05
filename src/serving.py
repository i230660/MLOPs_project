"""Stateless model API for hosted inference (Modal).

Serves one frozen model artifact: no replay listener, no console, no database. /predict
runs the same deterministic agent as the replay (validation, PSI drift, abstention rules)
on a caller-supplied OHLCV history, so hosted and local decisions agree.
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.model import load_incumbent
from src.operations.agent import decide
from src.policy import Policy


class Snapshot(BaseModel):
    bars: list[dict]          # daily OHLCV records: date, open, high, low, close, volume
    as_of: str | None = None  # optional: the session the latest bar must be


def create_app(root):
    incumbent = load_incumbent(Path(root))
    api = FastAPI(title="NVDA model API")

    def serving():
        if incumbent is None:
            raise HTTPException(503, "No valid model artifact")
        return incumbent

    @api.get("/health")
    def health():
        return {"status": "ok", "model_available": incumbent is not None}

    @api.get("/model")
    def model():
        return serving()[1]

    @api.post("/predict")
    def predict(snapshot: Snapshot):
        """Direction and P(up) for the session after the latest bar, or a justified abstention.

        Needs about 271 bars (250-row PSI window plus feature warm-up) to predict.
        """
        decision, _ = decide(snapshot.bars, serving(), [], Policy(), "api", snapshot.as_of)
        decision.pop("brier")  # no matured outcomes in a stateless call
        return decision

    return api
