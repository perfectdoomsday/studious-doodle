from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class TuningConfig(BaseModel):
    """Optuna settings persisted in a project's config_json."""

    enabled: bool = False
    n_trials: int = Field(default=30, ge=1, le=1000)
    cv_folds: int = Field(default=5, ge=2, le=10)
    timeout_seconds: int | None = Field(default=None, ge=1, le=86400)
    # Leave unset to let the training layer choose task-appropriate defaults.
    models: list[str] | None = None
    # Example: {"random_forest": {"n_estimators": {"type": "int", ...}}}
    search_spaces: dict[str, dict[str, dict[str, Any]]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_model_names(self) -> "TuningConfig":
        allowed = {
            "random_forest",
            "logistic_regression",
            "ridge",
        }
        if self.models is not None:
            unknown = sorted(set(self.models) - allowed)
            if unknown:
                raise ValueError(f"Unsupported tuning model(s): {unknown}")
            if len(set(self.models)) != len(self.models):
                raise ValueError("Tuning model names must be unique.")
        return self


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    dataset_id: str
    task_type: Literal["classification", "regression"]
    target_column: str = Field(min_length=1)
    feature_columns: list[str] = Field(min_length=1)
    random_seed: int = 42
    tuning: TuningConfig = Field(default_factory=TuningConfig)


class TuningConfigUpdate(BaseModel):
    tuning: TuningConfig


class PredictionRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=10000)


class MonitorRequest(BaseModel):
    dataset_id: str
    p_value_threshold: float = Field(default=0.05, gt=0, lt=1)

