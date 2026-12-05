from fastapi.testclient import TestClient

from src.policy import Policy
from src.serving import create_app
from tests.test_agent import Constant, install, market, rows_of


def test_model_api_predicts_with_the_served_artifact(tmp_path):
    bars = market(900)
    manifest = install(tmp_path, rows_of(bars), Constant(0.6), policy=Policy())[1]
    client = TestClient(create_app(tmp_path))
    assert client.get("/health").json() == {"status": "ok", "model_available": True}
    assert client.get("/model").json()["model_sha256"] == manifest["model_sha256"]
    decision = client.post("/predict", json={"bars": bars, "as_of": bars[-1]["date"]}).json()
    assert (decision["status"], decision["direction"], decision["probability_up"]) == ("PREDICTED", "UP", 0.6)
    assert decision["model_version"] == manifest["model_version"] and "brier" not in decision
    short = client.post("/predict", json={"bars": bars[-100:]}).json()
    assert short["reason_code"] == "INSUFFICIENT_DATA"
    wrong_day = client.post("/predict", json={"bars": bars, "as_of": "2099-01-01"}).json()
    assert wrong_day["reason_code"] == "INVALID_DATA"


def test_model_api_without_artifact_is_unavailable(tmp_path):
    client = TestClient(create_app(tmp_path))
    assert client.get("/health").json()["model_available"] is False
    assert client.post("/predict", json={"bars": []}).status_code == 503
