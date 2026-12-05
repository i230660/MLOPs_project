import json
from hashlib import sha256
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app


def test_monitoring_routes_and_artifact_readiness(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path))
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 503
        assert (tmp_path / "state.sqlite3").exists()
        assert client.get("/orders/random-identifier").status_code == 404
        artifact = tmp_path / "model.pkl"
        artifact.write_bytes(b"test artifact")
        (tmp_path / "model-manifest.json").write_text(json.dumps({
            "model_path": artifact.name, "model_version": "nvda-test",
            "model_sha256": sha256(artifact.read_bytes()).hexdigest(),
        }), encoding="utf-8")
        assert client.get("/ready").json() == {"ready": True, "model_version": "nvda-test"}
        metrics = client.get("/metrics").text
        assert 'nvda_model_info{version="nvda-test"} 1.0' in metrics
        assert "nvda_model_available 1.0" in metrics
        assert 'route="unmatched"' in metrics
        assert "random-identifier" not in metrics
        artifact.write_bytes(b"corrupt")
        assert client.get("/ready").status_code == 503


def test_dashboard_queries_match_alert_metrics():
    dashboard = json.loads(Path("monitoring/grafana/dashboards/nvda.json").read_text(encoding="utf-8"))
    queries = {target["expr"] for panel in dashboard["panels"] for target in panel["targets"]}
    assert {"nvda_feature_psi", "nvda_rolling_brier", "nvda_model_available", "nvda_model_info"} <= queries


def test_replay_metric_hooks_are_bounded():
    from prometheus_client import REGISTRY

    from src.operations.metrics import record_accepted_prediction, record_drift, record_retrain_outcome

    labels = {"status": "PREDICTED"}
    before = REGISTRY.get_sample_value("nvda_predictions_total", labels)
    record_accepted_prediction({"status": "PREDICTED", "direction": "UP", "probability_up": .75})
    assert REGISTRY.get_sample_value("nvda_predictions_total", labels) == before + 1
    record_drift({"rsi_14": .30}, .25, True)
    assert REGISTRY.get_sample_value("nvda_feature_psi", {"feature": "rsi_14"}) == .30
    assert REGISTRY.get_sample_value("nvda_rolling_brier") == .25
    record_retrain_outcome("rejected")
    assert REGISTRY.get_sample_value("nvda_candidate_decisions_total", {"decision": "rejected"}) >= 1
