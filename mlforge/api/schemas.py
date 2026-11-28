from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    dataset_id: str
    task_type: Literal["classification", "regression"]
    target_column: str = Field(min_length=1)
    feature_columns: list[str] = Field(min_length=1)
    random_seed: int = 42


class PredictionRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=10000)


class MonitorRequest(BaseModel):
    dataset_id: str
    p_value_threshold: float = Field(default=0.05, gt=0, lt=1)
