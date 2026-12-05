import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.settings import Settings


def test_offline_startup(monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path))
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.setenv("ROLL_NO", "00123")
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "roll_no": "00123"}


def test_replay_requires_identity_and_credentials():
    with pytest.raises(ValueError, match="MARKET_API_TOKEN"):
        Settings.from_env({"DATA_MODE": "replay"})


def test_replay_config_keeps_credentials_out_of_repr():
    settings = Settings.from_env({
        "DATA_MODE": "replay", "ROLL_NO": "00123", "MARKET_API_URL": "https://example.test/",
        "MARKET_API_TOKEN": "private-token", "SESSION_ID": "demo",
        "SLACK_WEBHOOK_URL": "private-webhook",
    })
    assert settings.roll_no == "00123"
    assert settings.market_api_url == "https://example.test"
    assert "private-token" not in repr(settings)
    assert "private-webhook" not in repr(settings)


@pytest.mark.parametrize(("name", "value"), [("BARS_LIMIT", "1501"), ("POLL_SECONDS", "NaN")])
def test_invalid_runtime_limits(name, value):
    with pytest.raises(ValueError, match=name):
        Settings.from_env({name: value})
