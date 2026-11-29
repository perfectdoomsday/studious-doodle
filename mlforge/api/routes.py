from __future__ import annotations

import json
import logging
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile

from mlforge.api.schemas import (
    MonitorRequest, PredictionRequest, ProjectCreate, TuningConfigUpdate,
)
from mlforge.core.config import settings
from mlforge.core.security import require_api_key
from mlforge.data.loader import SUPPORTED_EXTENSIONS, load_dataframe, save_upload, sha256_file
from mlforge.data.profiling import profile_dataset, quality_report
from mlforge.ml.metrics import evaluate_predictions
from mlforge.ml.monitoring import compare_data
from mlforge.ml.training import run_training
from mlforge.services import store

logger = logging.getLogger(__name__)
router = APIRouter(dependencies=[Depends(require_api_key)])


def _not_found(table: str, record_id: str) -> None:
    if store.get_one(table, record_id) is None:
        raise HTTPException(status_code=404, detail=f"{table[:-1].title()} '{record_id}' not found.")


def _decode_dataset(row: dict[str, Any]) -> dict[str, Any]:
    row["metadata"] = store.parse_json(row.pop("metadata_json", None), {})
    row.pop("path", None)
    return row


def _decode_model(row: dict[str, Any]) -> dict[str, Any]:
    row["metrics"] = store.parse_json(row.pop("metrics_json", None), {})
    row["metadata"] = store.parse_json(row.pop("metadata_json", None), {})
    row.pop("path", None)
    return row


@lru_cache(maxsize=32)
def _load_model(model_id: str, model_path: str):
    root = settings.models_dir.resolve()
    path = Path(model_path).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError("Model artifact path is invalid or missing.")
    return joblib.load(path)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "mlforge-api", "version": "0.1.0"}


@router.post("/datasets/upload")
def upload_dataset(
    file: UploadFile = File(...),
    source: str | None = Form(default=None),
    license_information: str | None = Form(default=None),
    privacy_classification: str = Form(default="unspecified"),
) -> dict[str, Any]:
    filename = Path(file.filename or "dataset.csv").name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=415, detail=f"Unsupported extension. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")
    dataset_id = str(uuid.uuid4())
    destination = settings.datasets_dir / f"{dataset_id}{suffix}"
    try:
        size = save_upload(file.file, destination, settings.max_upload_mb * 1024 * 1024)
        frame = load_dataframe(destination)
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    checksum = sha256_file(destination)
    profile = profile_dataset(frame)
    quality = quality_report(frame)
    metadata = {
        "source": source,
        "license_information": license_information,
        "privacy_classification": privacy_classification,
        "upload_bytes": size,
        "profile": profile,
        "quality": quality,
    }
    store.insert(
        "datasets",
        {
            "id": dataset_id,
            "filename": filename,
            "path": str(destination),
            "checksum": checksum,
            "rows": len(frame),
            "columns_count": len(frame.columns),
            "created_at": store.utc_now(),
            "metadata_json": json.dumps(metadata),
        },
    )
    return {"dataset_id": dataset_id, "filename": filename, "sha256": checksum, "profile": profile, "quality": quality}


@router.get("/datasets")
def list_datasets() -> list[dict[str, Any]]:
    return [_decode_dataset(row) for row in store.list_rows("datasets")]


@router.get("/datasets/{dataset_id}/profile")
def get_profile(dataset_id: str) -> dict[str, Any]:
    _not_found("datasets", dataset_id)
    row = store.get_one("datasets", dataset_id)
    metadata = store.parse_json(row["metadata_json"], {})
    return metadata.get("profile", {})


@router.get("/datasets/{dataset_id}/quality")
def get_quality(dataset_id: str) -> dict[str, Any]:
    _not_found("datasets", dataset_id)
    row = store.get_one("datasets", dataset_id)
    metadata = store.parse_json(row["metadata_json"], {})
    return metadata.get("quality", {})


@router.get("/datasets/{dataset_id}/preview")
def preview_dataset(dataset_id: str, limit: int = 50) -> dict[str, Any]:
    _not_found("datasets", dataset_id)
    row = store.get_one("datasets", dataset_id)
    frame = load_dataframe(row["path"]).head(max(1, min(limit, 500)))
    return {"columns": frame.columns.tolist(), "rows": json.loads(frame.to_json(orient="records", date_format="iso"))}


@router.post("/projects")
def create_project(payload: ProjectCreate) -> dict[str, Any]:
    _not_found("datasets", payload.dataset_id)
    dataset = store.get_one("datasets", payload.dataset_id)
    frame = load_dataframe(dataset["path"])
    if not payload.name.strip():
        raise HTTPException(status_code=422, detail="Project name cannot be blank.")
    if len(set(payload.feature_columns)) != len(payload.feature_columns):
        raise HTTPException(status_code=422, detail="Feature columns must be unique.")
    if payload.target_column not in frame.columns:
        raise HTTPException(status_code=422, detail="Target column does not exist in this dataset.")
    if payload.target_column in payload.feature_columns:
        raise HTTPException(status_code=422, detail="The target column cannot also be selected as an input feature.")
    unknown = sorted(set(payload.feature_columns) - set(frame.columns))
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown feature columns: {unknown}")
    project_id = str(uuid.uuid4())
    config = {
        "random_seed": payload.random_seed,
        "dataset_sha256": dataset["checksum"],
        "created_by": "local_user",
        "tuning": payload.tuning.model_dump(exclude_none=True),
    }
    store.insert(
        "projects",
        {
            "id": project_id,
            "name": payload.name,
            "dataset_id": payload.dataset_id,
            "task_type": payload.task_type,
            "target_column": payload.target_column,
            "features_json": json.dumps(payload.feature_columns),
            "config_json": json.dumps(config),
            "created_at": store.utc_now(),
        },
    )
    response_payload = payload.model_dump(exclude={"tuning"})
    return {
        "project_id": project_id,
        **response_payload,
        "tuning": config["tuning"],
        "config": config,
    }


@router.get("/projects")
def list_projects() -> list[dict[str, Any]]:
    results = store.list_rows("projects")
    for row in results:
        row["feature_columns"] = store.parse_json(row.pop("features_json"), [])
        row["config"] = store.parse_json(row.pop("config_json"), {})
    return results


@router.get("/projects/{project_id}/tuning")
def get_project_tuning(project_id: str) -> dict[str, Any]:
    """Return the saved Optuna configuration for a project."""
    _not_found("projects", project_id)
    project = store.get_one("projects", project_id)
    config = store.parse_json(project.get("config_json"), {})
    return {
        "project_id": project_id,
        "tuning": config.get(
            "tuning",
            {
                "enabled": False,
                "n_trials": 30,
                "cv_folds": 5,
                "search_spaces": {},
            },
        ),
    }


@router.put("/projects/{project_id}/tuning")
def update_project_tuning(
    project_id: str, payload: TuningConfigUpdate
) -> dict[str, Any]:
    """Replace a project's Optuna configuration without changing its dataset."""
    _not_found("projects", project_id)
    project = store.get_one("projects", project_id)

    tuning = payload.tuning.model_dump(exclude_none=True)
    task_type = project["task_type"]

    supported_for_task = (
        {"random_forest", "logistic_regression"}
        if task_type == "classification"
        else {"random_forest", "ridge"}
    )
    requested_models = tuning.get("models")
    if requested_models is not None:
        unsupported = sorted(set(requested_models) - supported_for_task)
        if unsupported:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Models {unsupported} are not supported for {task_type}. "
                    f"Choose from {sorted(supported_for_task)}."
                ),
            )

    # Validate search-space structure before persisting it. Detailed estimator
    # parameter validation still occurs when Optuna applies the parameters.
    for model_name, parameters in tuning.get("search_spaces", {}).items():
        if model_name not in supported_for_task:
            raise HTTPException(
                status_code=422,
                detail=f"Search space supplied for unsupported model '{model_name}'.",
            )
        for parameter_name, spec in parameters.items():
            if not isinstance(spec, dict):
                raise HTTPException(
                    status_code=422,
                    detail=f"Search-space parameter '{parameter_name}' must be an object.",
                )
            kind = spec.get("type")
            if kind not in {"int", "float", "categorical"}:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Invalid type for '{model_name}.{parameter_name}'. "
                        "Use int, float, or categorical."
                    ),
                )
            if kind == "categorical":
                if not isinstance(spec.get("choices"), list) or not spec["choices"]:
                    raise HTTPException(
                        status_code=422,
                        detail=f"'{model_name}.{parameter_name}' needs non-empty choices.",
                    )
            elif "low" not in spec or "high" not in spec:
                raise HTTPException(
                    status_code=422,
                    detail=f"'{model_name}.{parameter_name}' needs low and high bounds.",
                )
            elif spec["low"] >= spec["high"]:
                raise HTTPException(
                    status_code=422,
                    detail=f"'{model_name}.{parameter_name}' must have low < high.",
                )

    config = store.parse_json(project.get("config_json"), {})
    config["tuning"] = tuning
    store.update("projects", project_id, {"config_json": json.dumps(config)})
    return {"project_id": project_id, "tuning": tuning, "message": "Tuning configuration saved."}


@router.post("/projects/{project_id}/train", status_code=202)
def start_training(project_id: str, background_tasks: BackgroundTasks) -> dict[str, str]:
    _not_found("projects", project_id)
    job_id = str(uuid.uuid4())
    store.create_job(job_id, project_id)
    background_tasks.add_task(run_training, job_id, project_id)
    return {"job_id": job_id, "status": "queued", "message": "Training has been queued."}


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    _not_found("jobs", job_id)
    row = store.get_one("jobs", job_id)
    row["result"] = store.parse_json(row.pop("result_json"), None)
    return row


@router.get("/experiments")
def list_experiments() -> list[dict[str, Any]]:
    rows = store.list_rows("experiments")
    for row in rows:
        row["metrics"] = store.parse_json(row.pop("metrics_json"), {})
        row["summary"] = store.parse_json(row.pop("summary_json"), {})
    return rows


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str) -> dict[str, Any]:
    _not_found("experiments", experiment_id)
    row = store.get_one("experiments", experiment_id)
    row["metrics"] = store.parse_json(row.pop("metrics_json"), {})
    row["summary"] = store.parse_json(row.pop("summary_json"), {})
    return row


@router.get("/models")
def list_models() -> list[dict[str, Any]]:
    return [_decode_model(row) for row in store.list_rows("models")]


@router.get("/models/{model_id}")
def get_model(model_id: str) -> dict[str, Any]:
    _not_found("models", model_id)
    return _decode_model(store.get_one("models", model_id))


@router.post("/models/{model_id}/promote")
def promote_model(model_id: str) -> dict[str, str]:
    _not_found("models", model_id)
    model = store.get_one("models", model_id)
    for previous in store.list_rows("models", limit=1000):
        if previous["status"] == "production":
            store.update("models", previous["id"], {"status": "archived"})
    store.update("models", model_id, {"status": "production", "promoted_at": store.utc_now()})
    return {"model_id": model_id, "status": "production", "message": "Model explicitly promoted. Previous production version archived."}


@router.post("/models/{model_id}/predict")
def predict(model_id: str, payload: PredictionRequest) -> dict[str, Any]:
    _not_found("models", model_id)
    model = store.get_one("models", model_id)
    metadata = store.parse_json(model["metadata_json"], {})
    required = metadata.get("features", [])
    frame = pd.DataFrame(payload.rows)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing required features: {missing}")
    frame = frame[required]
    try:
        started = time.perf_counter()
        pipeline = _load_model(model_id, model["path"])
        predictions = pipeline.predict(frame).tolist()
        confidence = None
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(frame)
            confidence = probabilities.max(axis=1).tolist()
        return {
            "model_id": model_id,
            "predictions": [value.item() if hasattr(value, "item") else value for value in predictions],
            "confidence": confidence,
            "count": len(predictions),
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        }
    except Exception as exc:
        logger.exception("Prediction failed for model %s", model_id)
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc


@router.post("/models/{model_id}/evaluate")
def evaluate_model(model_id: str, dataset_id: str) -> dict[str, Any]:
    _not_found("models", model_id)
    _not_found("datasets", dataset_id)
    model = store.get_one("models", model_id)
    metadata = store.parse_json(model["metadata_json"], {})
    dataset = store.get_one("datasets", dataset_id)
    frame = load_dataframe(dataset["path"])
    target = metadata["target"]
    features = metadata["features"]
    if target not in frame.columns:
        raise HTTPException(status_code=422, detail=f"Dataset has no target column '{target}'.")
    usable = frame[features + [target]].dropna(subset=[target]).copy()
    y_true = usable[target].astype(str) if model["task_type"] == "classification" else pd.to_numeric(usable[target], errors="coerce")
    if model["task_type"] == "regression":
        valid = y_true.notna()
        usable, y_true = usable.loc[valid], y_true.loc[valid].astype(float)
    pipeline = _load_model(model_id, model["path"])
    predictions = pipeline.predict(usable[features])
    return {"model_id": model_id, "dataset_id": dataset_id, "metrics": evaluate_predictions(model["task_type"], y_true, predictions)}


@router.get("/models/{model_id}/card")
def get_model_card(model_id: str) -> dict[str, Any]:
    _not_found("models", model_id)
    model = store.get_one("models", model_id)
    metadata = store.parse_json(model["metadata_json"], {})
    card_path = Path(metadata.get("model_card_path", "")).resolve()
    if settings.models_dir.resolve() not in card_path.parents or not card_path.is_file():
        raise HTTPException(status_code=404, detail="Model card artifact is missing.")
    return json.loads(card_path.read_text(encoding="utf-8"))


@router.get("/models/{model_id}/explain")
def explain_model(model_id: str) -> dict[str, Any]:
    _not_found("models", model_id)
    model = store.get_one("models", model_id)
    metrics = store.parse_json(model["metrics_json"], {})
    return {
        "model_id": model_id,
        "method": "Permutation importance on the held-out test partition",
        "feature_importance": metrics.get("feature_importance", []),
        "caution": "Importance describes model reliance in this evaluation sample; it is not a causal explanation.",
    }


@router.post("/models/{model_id}/monitor")
def monitor_model(model_id: str, payload: MonitorRequest) -> dict[str, Any]:
    _not_found("models", model_id)
    _not_found("datasets", payload.dataset_id)
    model = store.get_one("models", model_id)
    metadata = store.parse_json(model["metadata_json"], {})
    reference_path = Path(metadata["reference_path"]).resolve()
    if settings.models_dir.resolve() not in reference_path.parents or not reference_path.is_file():
        raise HTTPException(status_code=404, detail="Model reference dataset is missing.")
    reference = pd.read_csv(reference_path)
    dataset = store.get_one("datasets", payload.dataset_id)
    current = load_dataframe(dataset["path"])
    features = metadata.get("features", [])
    missing = [column for column in features if column not in current.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Monitoring dataset is missing model features: {missing}")
    return compare_data(reference[features], current[features], payload.p_value_threshold)


@router.get("/monitoring/overview")
def monitoring_overview() -> dict[str, Any]:
    datasets = store.list_rows("datasets", 10000)
    models = store.list_rows("models", 10000)
    jobs = store.list_rows("jobs", 10000)
    experiments = store.list_rows("experiments", 10000)
    return {
        "datasets": len(datasets),
        "experiments": len(experiments),
        "models": len(models),
        "production_models": sum(row["status"] == "production" for row in models),
        "jobs": {status: sum(row["status"] == status for row in jobs) for status in ["queued", "running", "completed", "failed"]},
        "latest_jobs": jobs[:10],
    }
