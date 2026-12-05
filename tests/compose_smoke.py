"""Exercise the live Compose services from a fresh, offline deployment."""

import base64
import json
import os
from time import monotonic, sleep
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def request(service, port, path, headers=None):
    port = os.getenv(f"NVDA_{service}_PORT", str(port))
    url = f"http://127.0.0.1:{port}{path}"
    with urlopen(Request(url, headers=headers or {}), timeout=5) as response:
        return response.read()


def verify():
    health = json.loads(request("API", 8000, "/health"))
    assert health["status"] == "ok"
    assert b"nvda_model_available" in request("API", 8000, "/metrics")
    assert request("MLFLOW", 5000, "/health").strip() == b"OK"
    request("ALERTMANAGER", 9093, "/-/ready")

    rules = json.loads(request("PROMETHEUS", 9090, "/api/v1/rules"))
    assert any(rule["name"] == "NvdaPsiCritical"
               for group in rules["data"]["groups"] for rule in group["rules"])

    user = os.getenv("GRAFANA_ADMIN_USER", "admin")
    password = os.getenv("GRAFANA_ADMIN_PASSWORD", "admin")
    basic = base64.b64encode(f"{user}:{password}".encode()).decode()
    dash = json.loads(request("GRAFANA", 3000, "/api/dashboards/uid/nvda-operations",
                              {"Authorization": f"Basic {basic}"}))
    assert dash["dashboard"]["uid"] == "nvda-operations"
    assert dash["dashboard"]["panels"]

    path = "/api/v1/query?" + urlencode({"query": 'up{job="ml-api"}'})
    deadline = monotonic() + 60
    while monotonic() < deadline:
        try:
            targets = json.loads(request("PROMETHEUS", 9090, path))["data"]["result"]
            if any(target["value"][1] == "1" for target in targets):
                print("API, MLflow, Alertmanager, Grafana and Prometheus scrape verified")
                return
        except URLError:
            pass
        sleep(2)
    raise AssertionError("Prometheus did not scrape FastAPI")


if __name__ == "__main__":
    verify()
