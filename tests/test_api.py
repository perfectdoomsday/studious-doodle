from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from mlforge.api.main import app
from mlforge.api.schemas import ProjectCreate, TuningConfig, TuningConfigUpdate


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint_is_available(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_unknown_dataset_returns_404(client):
    response = client.get("/api/v1/datasets/does-not-exist/profile")
    assert response.status_code == 404


def test_tuning_config_defaults_are_safe():
    config = TuningConfig()
    assert config.enabled is False
    assert config.n_trials == 30
    assert config.cv_folds == 5
    assert config.timeout_seconds is None
    assert config.search_spaces == {}


@pytest.mark.parametrize(
    "payload",
    [
        {"n_trials": 0},
        {"n_trials": 1001},
        {"cv_folds": 1},
        {"cv_folds": 11},
        {"timeout_seconds": 0},
    ],
)
def test_tuning_config_rejects_out_of_range_values(payload):
    with pytest.raises(ValueError):
        TuningConfig(**payload)


def test_tuning_config_rejects_unknown_model_names():
    with pytest.raises(ValueError, match="Unsupported tuning model"):
        TuningConfig(models=["xgboost"])


def test_tuning_config_rejects_duplicate_models():
    with pytest.raises(ValueError, match="unique"):
        TuningConfig(models=["random_forest", "random_forest"])


def test_project_create_accepts_tuning_configuration():
    payload = ProjectCreate(
        name="Churn experiment",
        dataset_id="dataset-123",
        task_type="classification",
        target_column="churned",
        feature_columns=["age", "monthly_spend"],
        tuning={
            "enabled": True,
            "n_trials": 12,
            "cv_folds": 3,
            "models": ["random_forest"],
            "search_spaces": {
                "random_forest": {
                    "n_estimators": {
                        "type": "int",
                        "low": 50,
                        "high": 150,
                        "step": 50,
                    }
                }
            },
        },
    )
    assert payload.tuning.enabled is True
    assert payload.tuning.n_trials == 12
    assert payload.tuning.search_spaces["random_forest"]["n_estimators"]["high"] == 150


def test_tuning_config_update_schema():
    payload = TuningConfigUpdate(
        tuning={"enabled": True, "n_trials": 20, "cv_folds": 4}
    )
    assert payload.tuning.enabled is True
    assert payload.tuning.n_trials == 20
