from fastapi.testclient import TestClient

from mlforge.api.main import app


def test_health_endpoint_is_available():
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


def test_unknown_dataset_returns_404():
    with TestClient(app) as client:
        response = client.get("/api/v1/datasets/does-not-exist/profile")
        assert response.status_code == 404
