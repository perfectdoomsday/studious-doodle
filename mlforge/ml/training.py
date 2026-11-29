from __future__ import annotations

import json
import logging
import math
import subprocess
import time
import uuid
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from mlforge.core.config import settings
from mlforge.data.loader import load_dataframe
from mlforge.ml.metrics import evaluate_predictions
from mlforge.ml.preprocessing import build_preprocessor
from mlforge.services import store

logger = logging.getLogger(__name__)


# Config is read from projects.config_json. All values have safe defaults.
# Example:
# {
#   "random_seed": 42,
#   "tuning": {
#     "enabled": true,
#     "n_trials": 30,
#     "cv_folds": 5,
#     "timeout_seconds": null,
#     "models": ["logistic_regression", "random_forest"],
#     "search_spaces": {
#       "random_forest": {
#         "n_estimators": {"type": "int", "low": 100, "high": 700, "step": 50},
#         "max_depth": {"type": "categorical", "choices": [null, 5, 10, 20]},
#         "min_samples_split": {"type": "int", "low": 2, "high": 20},
#         "min_samples_leaf": {"type": "int", "low": 1, "high": 10}
#       }
#     }
#   }
# }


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
            "logistic_regression": LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=seed
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=250,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=1,
            ),
        }
    return {
        "baseline_mean": DummyRegressor(strategy="mean"),
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        ),
    }


def _split_data(X: pd.DataFrame, y: pd.Series, task_type: str, seed: int):
    class_count = y.nunique() if task_type == "classification" else 0
    test_rows = math.ceil(len(X) * 0.2)
    stratify = (
        y
        if task_type == "classification"
        and y.value_counts().min() >= 3
        and test_rows >= class_count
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
        X_trainval,
        y_trainval,
        test_size=0.25,
        random_state=seed,
        stratify=stratify_train,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test, X_trainval, y_trainval


def _build_pipeline(X: pd.DataFrame, estimator: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X)),
            ("model", clone(estimator)),
        ]
    )


def _primary_score(task_type: str, metrics: dict[str, Any]) -> float:
    if task_type == "classification":
        score = metrics.get("f1_weighted")
    else:
        score = metrics.get("r2")
    if score is None or not np.isfinite(float(score)):
        mae = metrics.get("mae")
        if mae is None or not np.isfinite(float(mae)):
            raise ValueError("Could not calculate a finite model-selection metric.")
        return -float(mae)
    return float(score)


def _default_search_space(model_name: str, task_type: str) -> dict[str, dict[str, Any]]:
    if model_name == "random_forest" and task_type == "classification":
        return {
            "n_estimators": {"type": "int", "low": 100, "high": 600, "step": 50},
            "max_depth": {"type": "categorical", "choices": [None, 5, 10, 20, 30]},
            "min_samples_split": {"type": "int", "low": 2, "high": 20},
            "min_samples_leaf": {"type": "int", "low": 1, "high": 10},
            "max_features": {"type": "categorical", "choices": ["sqrt", "log2", None]},
        }
    if model_name == "random_forest" and task_type == "regression":
        return {
            "n_estimators": {"type": "int", "low": 100, "high": 600, "step": 50},
            "max_depth": {"type": "categorical", "choices": [None, 5, 10, 20, 30]},
            "min_samples_split": {"type": "int", "low": 2, "high": 20},
            "min_samples_leaf": {"type": "int", "low": 1, "high": 10},
            "max_features": {"type": "categorical", "choices": [1.0, "sqrt", "log2"]},
        }
    if model_name == "logistic_regression":
        return {
            "C": {"type": "float", "low": 0.001, "high": 100.0, "log": True},
            "solver": {"type": "categorical", "choices": ["lbfgs", "liblinear"]},
        }
    if model_name == "ridge":
        return {
            "alpha": {"type": "float", "low": 0.0001, "high": 1000.0, "log": True}
        }
    return {}


def _suggest_parameters(trial: Any, search_space: dict[str, dict[str, Any]]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, spec in search_space.items():
        if not isinstance(spec, dict) or "type" not in spec:
            raise ValueError(
                f"Invalid search-space definition for '{name}'. "
                "Each parameter must define type and its bounds/choices."
            )
        kind = spec["type"].lower()
        if kind == "int":
            params[name] = trial.suggest_int(
                name,
                int(spec["low"]),
                int(spec["high"]),
                step=int(spec.get("step", 1)),
                log=bool(spec.get("log", False)),
            )
        elif kind == "float":
            params[name] = trial.suggest_float(
                name,
                float(spec["low"]),
                float(spec["high"]),
                step=spec.get("step"),
                log=bool(spec.get("log", False)),
            )
        elif kind == "categorical":
            choices = spec.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError(
                    f"Categorical parameter '{name}' needs a non-empty choices list."
                )
            params[name] = trial.suggest_categorical(name, choices)
        else:
            raise ValueError(
                f"Unsupported search-space type '{kind}' for parameter '{name}'. "
                "Use int, float, or categorical."
            )
    return params


def _make_cv(task_type: str, y: pd.Series, requested_folds: int, seed: int):
    folds = max(2, int(requested_folds))
    if task_type == "classification":
        smallest_class = int(y.value_counts().min())
        folds = min(folds, smallest_class)
        if folds < 2:
            raise ValueError(
                "TPE cross-validation needs at least 2 rows in every class. "
                "Add minority-class examples or reduce the requested CV folds."
            )
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed), folds
    folds = min(folds, len(y))
    if folds < 2:
        raise ValueError("Cross-validation needs at least 2 training rows.")
    return KFold(n_splits=folds, shuffle=True, random_state=seed), folds


def _configure_mlflow():
    try:
        import mlflow
        import mlflow.sklearn  # noqa: F401

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)
        return mlflow
    except Exception as exc:
        logger.warning("MLflow is unavailable; continuing with local tracking: %s", exc)
        return None


def _tune_model(
    *,
    model_name: str,
    base_estimator: Any,
    task_type: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int,
    tuning_config: dict[str, Any],
    mlflow: Any | None,
) -> dict[str, Any]:
    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError(
            "Optuna is required for hyperparameter tuning. Install it with "
            "`pip install optuna` and add `optuna` to requirements.txt."
        ) from exc

    default_space = _default_search_space(model_name, task_type)
    configured_spaces = tuning_config.get("search_spaces", {})
    search_space = configured_spaces.get(model_name, default_space)
    if not search_space:
        logger.info("No search space configured for %s; skipping tuning.", model_name)
        return {
            "model": model_name,
            "status": "skipped",
            "reason": "No search space is defined for this model.",
        }

    cv, actual_folds = _make_cv(
        task_type, y_train, int(tuning_config.get("cv_folds", 5)), seed
    )
    scoring = "f1_weighted" if task_type == "classification" else "r2"
    n_trials = max(1, int(tuning_config.get("n_trials", 30)))
    timeout = tuning_config.get("timeout_seconds")
    timeout = int(timeout) if timeout not in (None, "", 0) else None

    def objective(trial: Any) -> float:
        params = _suggest_parameters(trial, search_space)
        estimator = clone(base_estimator).set_params(**params)
        pipeline = _build_pipeline(X_train, estimator)
        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        trial.set_user_attr("cv_std", std_score)
        trial.set_user_attr("cv_scores", [float(score) for score in scores])

        if mlflow is not None:
            try:
                with mlflow.start_run(
                    run_name=f"optuna-{model_name}-trial-{trial.number}",
                    nested=True,
                ):
                    mlflow.set_tags(
                        {
                            "stage": "optuna_trial",
                            "model": model_name,
                            "trial_number": str(trial.number),
                        }
                    )
                    mlflow.log_params(_json_safe(params))
                    mlflow.log_metric("cv_mean_score", mean_score)
                    mlflow.log_metric("cv_std_score", std_score)
            except Exception as exc:
                logger.warning("Could not log Optuna trial to MLflow: %s", exc)
        return mean_score

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        gc_after_trial=True,
        show_progress_bar=False,
    )

    if study.best_trial is None:
        raise RuntimeError(f"Optuna did not complete a successful trial for {model_name}.")

    best_estimator = clone(base_estimator).set_params(**study.best_params)
    return {
        "model": model_name,
        "status": "completed",
        "best_params": _json_safe(study.best_params),
        "cv_mean_score": float(study.best_value),
        "cv_std_score": float(study.best_trial.user_attrs.get("cv_std", 0.0)),
        "cv_folds": actual_folds,
        "n_trials_completed": len(study.trials),
        "best_estimator": best_estimator,
        "study": study,
    }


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
        project_config = json.loads(project.get("config_json") or "{}")

        if task_type not in {"classification", "regression"}:
            raise ValueError("Task type must be 'classification' or 'regression'.")
        if target not in frame.columns:
            raise ValueError(f"Target column '{target}' was not found in the uploaded dataset.")
        if target in feature_columns:
            raise ValueError("The target column cannot also be selected as a feature.")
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
            raise ValueError(
                "The target appears to be high-cardinality. This release supports "
                "ordinary classification, not ID prediction."
            )

        seed = int(project_config.get("random_seed", settings.random_seed))
        X_train, X_val, X_test, y_train, y_val, y_test, X_trainval, y_trainval = (
            _split_data(X, y, task_type, seed)
        )
        if task_type == "classification" and y_train.nunique() < 2:
            raise ValueError(
                "The training partition contains only one class. Add examples for "
                "rare classes or revise the dataset/split design."
            )

        tuning_config = project_config.get("tuning", {})
        tuning_enabled = bool(tuning_config.get("enabled", True))
        mlflow = _configure_mlflow()
        candidates = _make_candidates(task_type, seed)
        scored: list[dict[str, Any]] = []
        estimator_by_name: dict[str, Any] = {}
        tuning_results: list[dict[str, Any]] = []

        store.set_job(job_id, "running", "Training baseline and candidate models")
        for name, estimator in candidates.items():
            pipeline = _build_pipeline(X_train, estimator)
            pipeline.fit(X_train, y_train)
            validation_prediction = pipeline.predict(X_val)
            metrics = evaluate_predictions(task_type, y_val, validation_prediction)
            scored.append(
                {
                    "model": name,
                    "selection_score": _primary_score(task_type, metrics),
                    "validation_metrics": _json_safe(metrics),
                    "model_variant": "default",
                }
            )
            estimator_by_name[name] = estimator

        if tuning_enabled:
            optuna_models = tuning_config.get(
                "models",
                ["logistic_regression", "random_forest"]
                if task_type == "classification"
                else ["ridge", "random_forest"],
            )
            unknown_models = [name for name in optuna_models if name not in candidates]
            if unknown_models:
                raise ValueError(
                    f"Unsupported tuning model(s): {unknown_models}. "
                    f"Available models: {list(candidates)}"
                )

            tuning_parent = None
            if mlflow is not None:
                try:
                    tuning_parent = mlflow.start_run(
                        run_name=f"optuna-tuning-{project_id[:8]}",
                        tags={"stage": "optuna_tuning", "project_id": project_id},
                    )
                    tuning_parent.__enter__()
                except Exception as exc:
                    logger.warning("Could not start MLflow tuning run: %s", exc)
                    tuning_parent = None

            try:
                for model_name in optuna_models:
                    store.set_job(
                        job_id,
                        "running",
                        f"Optuna TPE tuning: {model_name}",
                    )
                    result = _tune_model(
                        model_name=model_name,
                        base_estimator=candidates[model_name],
                        task_type=task_type,
                        X_train=X_train,
                        y_train=y_train,
                        seed=seed,
                        tuning_config=tuning_config,
                        mlflow=mlflow,
                    )
                    public_result = {
                        key: value
                        for key, value in result.items()
                        if key not in {"best_estimator", "study"}
                    }
                    tuning_results.append(public_result)

                    if result.get("status") != "completed":
                        continue

                    tuned_estimator = result["best_estimator"]
                    tuned_pipeline = _build_pipeline(X_train, tuned_estimator)
                    tuned_pipeline.fit(X_train, y_train)
                    validation_prediction = tuned_pipeline.predict(X_val)
                    validation_metrics = evaluate_predictions(
                        task_type, y_val, validation_prediction
                    )
                    tuned_name = f"{model_name}_tuned"
                    estimator_by_name[tuned_name] = tuned_estimator
                    scored.append(
                        {
                            "model": tuned_name,
                            "base_model": model_name,
                            "model_variant": "optuna_tpe",
                            "best_params": result["best_params"],
                            "cv_mean_score": result["cv_mean_score"],
                            "cv_std_score": result["cv_std_score"],
                            "validation_metrics": _json_safe(validation_metrics),
                            "selection_score": _primary_score(
                                task_type, validation_metrics
                            ),
                        }
                    )
            finally:
                if tuning_parent is not None:
                    try:
                        tuning_parent.__exit__(None, None, None)
                    except Exception as exc:
                        logger.warning("Could not close MLflow tuning run: %s", exc)

        best = max(scored, key=lambda item: item["selection_score"])
        best_name = best["model"]
        selected_estimator = estimator_by_name[best_name]

        store.set_job(
            job_id,
            "running",
            f"Refitting selected model ({best_name}) and evaluating once on holdout test data",
        )
        final_pipeline = _build_pipeline(X_trainval, selected_estimator)
        final_pipeline.fit(X_trainval, y_trainval)
        test_predictions = final_pipeline.predict(X_test)
        test_metrics = evaluate_predictions(task_type, y_test, test_predictions)

        importance = permutation_importance(
            final_pipeline,
            X_test,
            y_test,
            scoring="f1_weighted" if task_type == "classification" else "r2",
            n_repeats=5,
            random_state=seed,
            n_jobs=1,
        )
        feature_importance = sorted(
            [
                {
                    "feature": str(feature),
                    "importance_mean": float(mean),
                    "importance_std": float(std),
                }
                for feature, mean, std in zip(
                    feature_columns,
                    importance.importances_mean,
                    importance.importances_std,
                )
            ],
            key=lambda item: item["importance_mean"],
            reverse=True,
        )

        model_id = str(uuid.uuid4())
        model_dir = settings.models_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "pipeline.joblib"
        joblib.dump(final_pipeline, model_path)

        reference_path = model_dir / "reference.csv"
        split_indices_path = model_dir / "split_indices.json"
        split_indices_path.write_text(
            json.dumps(
                {
                    "train": X_train.index.tolist(),
                    "validation": X_val.index.tolist(),
                    "test": X_test.index.tolist(),
                    "random_seed": seed,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        X_trainval.sample(
            min(len(X_trainval), 2000), random_state=seed
        ).to_csv(reference_path, index=False)

        elapsed = round(time.perf_counter() - started, 3)
        metrics_payload = _json_safe(
            {
                "validation_comparison": scored,
                "selected_model": best_name,
                "selected_model_params": selected_estimator.get_params(deep=False),
                "tuning": {
                    "enabled": tuning_enabled,
                    "sampler": "TPESampler" if tuning_enabled else None,
                    "results": tuning_results,
                },
                "test_metrics": test_metrics,
                "feature_importance": feature_importance,
                "split_sizes": {
                    "train": len(X_train),
                    "validation": len(X_val),
                    "test": len(X_test),
                },
                "training_seconds": elapsed,
            }
        )

        model_card = {
            "model_id": model_id,
            "model_name": best_name,
            "task_type": task_type,
            "intended_use": "Predict the user-selected target from the selected tabular input features.",
            "dataset": {
                "dataset_id": dataset["id"],
                "filename": dataset["filename"],
                "sha256": dataset["checksum"],
            },
            "target": target,
            "features": feature_columns,
            "split_method": (
                "Random holdout: 60% train, 20% validation, 20% test; "
                "stratified when class counts permit."
            ),
            "selected_using": (
                "Validation score after optional Optuna TPE cross-validation; "
                "the final test set was held out until final evaluation."
            ),
            "tuning": {
                "enabled": tuning_enabled,
                "method": "Optuna TPE",
                "cv_strategy": (
                    "StratifiedKFold" if task_type == "classification" else "KFold"
                ),
                "cv_folds_requested": tuning_config.get("cv_folds", 5),
            },
            "random_seed": seed,
            "split_sizes": {
                "train": len(X_train),
                "validation": len(X_val),
                "test": len(X_test),
            },
            "evaluation": test_metrics,
            "limitations": [
                "The initial release is designed for independent tabular rows; time/group-dependent data requires a suitable split strategy.",
                "Automatic quality checks cannot prove the absence of target leakage or sampling bias.",
                "Evaluation results are only representative of the supplied dataset and split.",
                "Feature importance reflects model reliance, not causality.",
                "Tuning search spaces and CV scores are dataset-dependent and do not guarantee better generalization.",
            ],
            "ethical_considerations": (
                "Review subgroup performance, consent, privacy, and domain-specific "
                "legal obligations before consequential use."
            ),
            "deployment_requirements": (
                "Python environment with the project's pinned scikit-learn, "
                "joblib, and Optuna dependencies."
            ),
            "created_at": store.utc_now(),
        }

        (model_dir / "metrics.json").write_text(
            json.dumps(metrics_payload, indent=2, default=str), encoding="utf-8"
        )
        (model_dir / "model_card.json").write_text(
            json.dumps(model_card, indent=2), encoding="utf-8"
        )

        mlflow_run_id = None
        if mlflow is not None:
            try:
                with mlflow.start_run(
                    run_name=f"{best_name}-{model_id[:8]}",
                    tags={"stage": "final_model", "project_id": project_id},
                ) as run:
                    mlflow_run_id = run.info.run_id
                    mlflow.log_params(
                        {
                            "task_type": task_type,
                            "target": target,
                            "selected_model": best_name,
                            "dataset_id": dataset["id"],
                            "dataset_sha256": dataset["checksum"],
                            "random_seed": seed,
                            "feature_count": len(feature_columns),
                            "tuning_enabled": tuning_enabled,
                            "git_commit": _git_commit(),
                        }
                    )
                    selected_params = selected_estimator.get_params(deep=False)
                    mlflow.log_params(
                        {
                            f"model_{key}": str(value)
                            for key, value in selected_params.items()
                            if isinstance(value, (str, int, float, bool))
                            or value is None
                        }
                    )
                    numeric_metrics = {
                        f"test_{key}": float(value)
                        for key, value in test_metrics.items()
                        if isinstance(value, (int, float))
                        and value is not None
                        and np.isfinite(float(value))
                    }
                    mlflow.log_metrics(numeric_metrics)
                    mlflow.log_artifact(str(model_dir / "model_card.json"))
                    mlflow.log_artifact(str(model_dir / "metrics.json"))
                    mlflow.log_artifact(str(split_indices_path))
                    mlflow.sklearn.log_model(final_pipeline, artifact_path="model")
            except Exception as tracking_error:
                logger.warning(
                    "MLflow tracking unavailable; local model persistence succeeded: %s",
                    tracking_error,
                )

        store.insert(
            "models",
            {
                "id": model_id,
                "project_id": project_id,
                "name": best_name,
                "task_type": task_type,
                "path": str(model_path),
                "status": "development",
                "metrics_json": json.dumps(metrics_payload, default=str),
                "metadata_json": json.dumps(
                    {
                        "model_card_path": str(model_dir / "model_card.json"),
                        "reference_path": str(reference_path),
                        "mlflow_run_id": mlflow_run_id,
                        "features": feature_columns,
                        "target": target,
                        "split_indices_path": str(split_indices_path),
                    },
                    default=str,
                ),
                "created_at": store.utc_now(),
                "promoted_at": None,
            },
        )
        store.update(
            "experiments",
            experiment_id,
            {
                "model_id": model_id,
                "status": "completed",
                "metrics_json": json.dumps(metrics_payload, default=str),
                "summary_json": json.dumps(
                    {
                        "selected_model": best_name,
                        "mlflow_run_id": mlflow_run_id,
                        "tuning_enabled": tuning_enabled,
                    },
                    default=str,
                ),
            },
        )
        result = {
            "experiment_id": experiment_id,
            "model_id": model_id,
            "selected_model": best_name,
            "metrics": metrics_payload,
            "mlflow_run_id": mlflow_run_id,
        }
        store.set_job(
            job_id, "completed", "Training and evaluation completed", result=result
        )

    except Exception as exc:
        logger.exception("Training job %s failed", job_id)
        store.update(
            "experiments",
            experiment_id,
            {
                "status": "failed",
                "summary_json": json.dumps({"error": str(exc)}),
            },
        )
        store.set_job(job_id, "failed", "Training failed", error=str(exc))


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unavailable"
