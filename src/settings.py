"""Runtime configuration shared by the API and future workers."""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: Path
    evidence_path: Path
    market_api_url: str
    market_api_token: str = field(repr=False)
    session_id: str
    poll_seconds: float
    bars_limit: int
    slack_webhook_url: str = field(repr=False)
    mlflow_tracking_uri: str = field(repr=False)
    log_level: str

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        values = os.environ if env is None else env
        mode = values.get("DATA_MODE", "offline").strip().lower()
        if mode not in {"offline", "replay"}:
            raise ValueError("DATA_MODE must be offline or replay")
        level = values.get("LOG_LEVEL", "INFO").strip().upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("LOG_LEVEL is invalid")
        try:
            poll_seconds = float(values.get("POLL_SECONDS", "5"))
            bars_limit = int(values.get("BARS_LIMIT", "750"))
        except ValueError:
            raise ValueError("POLL_SECONDS and BARS_LIMIT must be numeric") from None
        if not math.isfinite(poll_seconds) or poll_seconds <= 0:
            raise ValueError("POLL_SECONDS must be positive and finite")
        if not 1 <= bars_limit <= 1500:
            raise ValueError("BARS_LIMIT must be an integer from 1 to 1500")

        roll_no = values.get("ROLL_NO", "").strip()
        url = values.get("MARKET_API_URL", "").strip().rstrip("/")
        token = values.get("MARKET_API_TOKEN", "").strip()
        session = values.get("SESSION_ID", "").strip()
        if mode == "replay":
            missing = [name for name, value in (
                ("ROLL_NO", roll_no), ("MARKET_API_URL", url),
                ("MARKET_API_TOKEN", token), ("SESSION_ID", session),
            ) if not value]
            if missing:
                raise ValueError("Replay requires " + ", ".join(missing))
            try:
                parsed = urlsplit(url)
                valid_url = (parsed.scheme in {"http", "https"} and parsed.hostname
                             and not parsed.username and parsed.password is None
                             and not parsed.query and not parsed.fragment
                             and not parsed.path.endswith("/v1"))
                parsed.port
            except ValueError:
                valid_url = False
            if not valid_url:
                raise ValueError("MARKET_API_URL must be an HTTP(S) base URL without /v1")

        return cls(
            roll_no=roll_no, data_mode=mode,
            dataset_path=Path(values.get("DATASET_PATH", "/data/all_stocks_5yr.csv")),
            evidence_path=Path(values.get("EVIDENCE_PATH", "/evidence")),
            market_api_url=url, market_api_token=token, session_id=session,
            poll_seconds=poll_seconds, bars_limit=bars_limit,
            slack_webhook_url=values.get("SLACK_WEBHOOK_URL", ""),
            mlflow_tracking_uri=values.get("MLFLOW_TRACKING_URI", ""),
            log_level=level,
        )
