from __future__ import annotations

import json
import logging
import math
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from mlforge.core.config import settings
from mlforge.data.loader import load_dataframe
from mlforge.ml.metrics import evaluate_predictions
from mlforge.ml.preprocessing import build_preprocessor
from mlforge.services import store

logger = logging.getLogger(__name__)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _make_candidates(task_type: str, seed: int) -> dict[str, Any]:
    if task_type == "classification":
        return {
            "baseline_most_frequent": DummyClassifier(strategy="most_frequent"),
            "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
            "random_forest": RandomForestClassifier(
                n_estimators=250, min_samples_leaf=2, class_weight="balanced_subsample",
                random_state=seed, n_jobs=-1,
            ),
        }
    return {
        "baseline_mean": DummyRegressor(strategy="mean"),
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=seed, n_jobs=-1,
        ),
    }


def _split_data(X: pd.DataFrame, y: pd.Series, task_type: str, seed: int):
    class_count = y.nunique() if task_type == "classification" else 0
    test_rows = math.ceil(len(X) * 0.2)
    stratify = (
        y if task_type == "classification" and y.value_counts().min() >= 3 and test_rows >= class_count
        else None
    )
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=stratify
    )
    validation_rows = math.ceil(len(X_trainval) * 0.25)
    stratify_train = (
        y_trainval
        if task_type == "classification"
        and y_trainval.value_counts().min() >= 2
        and validation_rows >= y_trainval.nunique()
        else None
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=seed, stratify=stratify_train
    )
    return X_train, X_val, X_test, y_train, y_val, y_test, X_trainval, y_trainval


def run_training(job_id: str, project_id: str) -> None:
    project = store.get_one("projects", project_id)
    if project is None:
        store.set_job(job_id, "failed", "Project not found", error="Project not found")
        return
    started = time.perf_counter()
    experiment_id = str(uuid.uuid4())
    store.set_job(job_id, "running", "Loading dataset and preparing train/validation/test splits")
    store.insert(
        "experiments",
        {
            "id": experiment_id,
            "project_id": project_id,
            "job_id": job_id,
            "model_id": None,
            "status": "running",
            "metrics_json": None,
            "summary_json": None,
            "created_at": store.utc_now(),
        },
    )
    try:
        dataset = store.get_one("datasets", project["dataset_id"])
        if dataset is None:
            raise ValueError("The project's dataset record no longer exists.")
        frame = load_dataframe(dataset["path"])
        target = project["target_column"]
        feature_columns = json.loads(project["features_json"])
        task_type = project["task_type"]
        if target not in frame.columns:
            raise ValueError(f"Target column '{target}' was not found in the uploaded dataset.")
        if not feature_columns:
            raise ValueError("Select at least one feature column.")
        missing_features = [column for column in feature_columns if column not in frame.columns]
        if missing_features:
            raise ValueError(f"Unknown feature columns: {missing_features}")
        usable = frame[feature_columns + [target]].copy()
        usable = usable.replace([np.inf, -np.inf], np.nan)
        usable = usable.dropna(subset=[target])
        if task_type == "regression":
            usable[target] = pd.to_numeric(usable[target], errors="coerce")
            usable = usable.dropna(subset=[target])
            y = usable[target].astype(float)
        else:
            y = usable[target].astype(str)
        X = usable[feature_columns].copy()
        for column in X.select_dtypes(include=["datetime", "datetimetz"]).columns:
            X[column] = X[column].astype(str)
        if len(X) < 30:
            raise ValueError("At least 30 rows with a non-null target are required for this release.")
        if task_type == "classification" and y.nunique() < 2:
            raise ValueError("Classification requires at least two target classes.")
        if task_type == "classification" and y.nunique() > 30:
            raise ValueError("The target appears to be high-cardinality. This release supports ordinary classification, not ID prediction.")

        seed = int(json.loads(project["config_json"]).get("random_seed", settings.random_seed))
        X_train, X_val, X_test, y_train, y_val, y_test, X_trainval, y_trainval = _split_data(X, y, task_type, seed)
        if task_type == "classification" and y_train.nunique() < 2:
            raise ValueError("The training partition contains only one class. Add examples for rare classes or revise the dataset/split design.")
        candidates = _make_candidates(task_type, seed)
        scored: list[dict[str, Any]] = []
        store.set_job(job_id, "running", "Training baseline and candidate models")
        for name, estimator in candidates.items():
            pipeline = Pipeline(
                steps=[("preprocessor", build_preprocessor(X_train)), ("model", estimator)]
            )
            pipeline.fit(X_train, y_train)
            validation_prediction = pipeline.predict(X_val)
            metrics = evaluate_predictions(task_type, y_val, validation_prediction)
            primary = metrics["f1_weighted"] if task_type == "classification" else metrics["r2"]
            if primary is None:
                primary = -metrics["mae"]
            scored.append({"model": name, "validation_metrics": _json_safe(metrics), "selection_score": float(primary)})
        best = max(scored, key=lambda item: item["selection_score"])
        best_name = best["model"]
        store.set_job(job_id, "running", f"Refitting selected model ({best_name}) and evaluating once on holdout test data")
        final_pipeline = Pipeline(
            steps=[("preprocessor", build_preprocessor(X_trainval)), ("model", _make_candidates(task_type, seed)[best_name])]
        )
        final_pipeline.fit(X_trainval, y_trainval)
        test_predictions = final_pipeline.predict(X_test)
        test_metrics = evaluate_predictions(task_type, y_test, test_predictions)
        importance = permutation_importance(
            final_pipeline, X_test, y_test,
            scoring="f1_weighted" if task_type == "classification" else "r2",
            n_repeats=5, random_state=seed, n_jobs=-1,
        )
        feature_importance = sorted(
            [
                {"feature": str(feature), "importance_mean": float(mean), "importance_std": float(std)}
                for feature, mean, std in zip(feature_columns, importance.importances_mean, importance.importances_std)
            ],
            key=lambda item: item["importance_mean"], reverse=True,
        )
        model_id = str(uuid.uuid4())
        model_dir = settings.models_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "pipeline.joblib"
        joblib.dump(final_pipeline, model_path)
        reference_path = model_dir / "reference.csv"
        split_indices_path = model_dir / "split_indices.json"
        split_indices_path.write_text(json.dumps({
            "train": X_train.index.tolist(),
            "validation": X_val.index.tolist(),
            "test": X_test.index.tolist(),
            "random_seed": seed,
        }, indent=2, default=str), encoding="utf-8")
        X_trainval.sample(min(len(X_trainval), 2000), random_state=seed).to_csv(reference_path, index=False)
        elapsed = round(time.perf_counter() - started, 3)
        metrics_payload = _json_safe({
            "validation_comparison": scored,
            "selected_model": best_name,
            "test_metrics": test_metrics,
            "feature_importance": feature_importance,
            "split_sizes": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
            "training_seconds": elapsed,
        })
        model_card = {
            "model_id": model_id,
            "model_name": best_name,
            "task_type": task_type,
            "intended_use": "Predict the user-selected target from the selected tabular input features.",
            "dataset": {"dataset_id": dataset["id"], "filename": dataset["filename"], "sha256": dataset["checksum"]},
            "target": target,
            "features": feature_columns,
            "split_method": "Random holdout: 60% train, 20% validation, 20% test; stratified when class counts permit.",
            "selected_using": "Validation score only; final test set was held out until final evaluation.",
            "random_seed": seed,
            "split_sizes": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
            "evaluation": test_metrics,
            "limitations": [
                "The initial release is designed for independent tabular rows; time/group-dependent data requires a suitable split strategy.",
                "Automatic quality checks cannot prove the absence of target leakage or sampling bias.",
                "Evaluation results are only representative of the supplied dataset and split.",
                "Feature importance reflects model reliance, not causality.",
            ],
            "ethical_considerations": "Review subgroup performance, consent, privacy, and domain-specific legal obligations before consequential use.",
            "deployment_requirements": "Python environment with the project's pinned scikit-learn and joblib dependencies.",
            "created_at": store.utc_now(),
        }
        (model_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
        (model_dir / "model_card.json").write_text(json.dumps(model_card, indent=2), encoding="utf-8")

        mlflow_run_id = None
        try:
            import mlflow
            import mlflow.sklearn  # noqa: F401

            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            mlflow.set_experiment(settings.mlflow_experiment_name)
            with mlflow.start_run(run_name=f"{best_name}-{model_id[:8]}") as run:
                mlflow_run_id = run.info.run_id
                mlflow.log_params({
                    "task_type": task_type,
                    "target": target,
                    "selected_model": best_name,
                    "dataset_id": dataset["id"],
                    "dataset_sha256": dataset["checksum"],
                    "random_seed": seed,
                    "feature_count": len(feature_columns),
                    "git_commit": _git_commit(),
                })
                numeric_metrics = {
                    f"test_{key}": float(value)
                    for key, value in test_metrics.items()
                    if isinstance(value, (int, float)) and value is not None
                }
                mlflow.log_metrics(numeric_metrics)
                mlflow.log_artifact(str(model_dir / "model_card.json"))
                mlflow.log_artifact(str(model_dir / "metrics.json"))
                mlflow.log_artifact(str(split_indices_path))
                mlflow.sklearn.log_model(final_pipeline, artifact_path="model")
        except Exception as tracking_error:  # tracking must not invalidate a successful local model
            logger.warning("MLflow tracking unavailable; local model persistence succeeded: %s", tracking_error)

        store.insert(
            "models",
            {
                "id": model_id,
                "project_id": project_id,
                "name": best_name,
                "task_type": task_type,
                "path": str(model_path),
                "status": "development",
                "metrics_json": json.dumps(metrics_payload),
                "metadata_json": json.dumps({"model_card_path": str(model_dir / "model_card.json"), "reference_path": str(reference_path), "mlflow_run_id": mlflow_run_id, "features": feature_columns, "target": target, "split_indices_path": str(split_indices_path)}),
                "created_at": store.utc_now(),
                "promoted_at": None,
            },
        )
        store.update(
            "experiments", experiment_id,
            {"model_id": model_id, "status": "completed", "metrics_json": json.dumps(metrics_payload), "summary_json": json.dumps({"selected_model": best_name, "mlflow_run_id": mlflow_run_id})},
        )
        result = {"experiment_id": experiment_id, "model_id": model_id, "selected_model": best_name, "metrics": metrics_payload, "mlflow_run_id": mlflow_run_id}
        store.set_job(job_id, "completed", "Training and evaluation completed", result=result)
    except Exception as exc:
        logger.exception("Training job %s failed", job_id)
        store.update("experiments", experiment_id, {"status": "failed", "summary_json": json.dumps({"error": str(exc)})})
        store.set_job(job_id, "failed", "Training failed", error=str(exc))


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unavailable"
