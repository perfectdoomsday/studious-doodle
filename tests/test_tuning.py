from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression

from mlforge.ml.training import (
    _default_search_space,
    _make_candidates,
    _make_cv,
    _primary_score,
    _suggest_parameters,
    _tune_model,
)


class FakeTrial:
    """Small Optuna Trial stand-in for testing parameter suggestion mapping."""

    def __init__(self):
        self.calls = {}

    def suggest_int(self, name, low, high, step=1, log=False):
        self.calls[name] = ("int", low, high, step, log)
        return low

    def suggest_float(self, name, low, high, step=None, log=False):
        self.calls[name] = ("float", low, high, step, log)
        return low

    def suggest_categorical(self, name, choices):
        self.calls[name] = ("categorical", choices)
        return choices[0]


def test_default_search_spaces_are_task_appropriate():
    classification_space = _default_search_space("random_forest", "classification")
    regression_space = _default_search_space("random_forest", "regression")

    assert classification_space["n_estimators"]["type"] == "int"
    assert regression_space["max_features"]["type"] == "categorical"
    assert _default_search_space("logistic_regression", "classification")
    assert _default_search_space("ridge", "regression")
    assert _default_search_space("unknown_model", "classification") == {}


def test_suggest_parameters_maps_supported_types():
    trial = FakeTrial()
    space = {
        "depth": {"type": "int", "low": 2, "high": 8, "step": 2},
        "regularization": {"type": "float", "low": 0.001, "high": 1.0, "log": True},
        "solver": {"type": "categorical", "choices": ["lbfgs", "liblinear"]},
    }

    params = _suggest_parameters(trial, space)

    assert params == {
        "depth": 2,
        "regularization": 0.001,
        "solver": "lbfgs",
    }
    assert trial.calls["depth"] == ("int", 2, 8, 2, False)
    assert trial.calls["regularization"] == ("float", 0.001, 1.0, None, True)
    assert trial.calls["solver"] == ("categorical", ["lbfgs", "liblinear"])


@pytest.mark.parametrize(
    "space, message",
    [
        ({"depth": {"low": 2, "high": 8}}, "must define type"),
        ({"solver": {"type": "categorical", "choices": []}}, "non-empty choices"),
        ({"depth": {"type": "unsupported", "low": 1, "high": 2}}, "Unsupported search-space type"),
    ],
)
def test_suggest_parameters_rejects_invalid_spaces(space, message):
    with pytest.raises(ValueError, match=message):
        _suggest_parameters(FakeTrial(), space)


def test_cv_uses_stratified_folds_for_classification():
    _, y = make_classification(
        n_samples=60,
        n_features=5,
        n_informative=3,
        n_redundant=0,
        random_state=7,
    )
    splitter, folds = _make_cv(
        "classification", pd.Series(y), requested_folds=5, seed=7
    )

    assert splitter.__class__.__name__ == "StratifiedKFold"
    assert folds == 5


def test_cv_uses_kfold_for_regression():
    _, y = make_regression(n_samples=40, n_features=4, random_state=7)
    splitter, folds = _make_cv(
        "regression", pd.Series(y), requested_folds=4, seed=7
    )

    assert splitter.__class__.__name__ == "KFold"
    assert folds == 4


def test_classification_cv_caps_folds_at_smallest_class():
    y = pd.Series(["a"] * 8 + ["b"] * 3)
    splitter, folds = _make_cv(
        "classification", y, requested_folds=5, seed=11
    )

    assert splitter.n_splits == 3
    assert folds == 3


def test_classification_cv_requires_two_rows_per_class():
    y = pd.Series(["a"] * 10 + ["b"])
    with pytest.raises(ValueError, match="at least 2 rows in every class"):
        _make_cv("classification", y, requested_folds=5, seed=1)


def test_primary_score_uses_negative_mae_when_r2_unavailable():
    assert _primary_score("regression", {"r2": None, "mae": 2.5}) == -2.5


def test_primary_score_rejects_missing_fallback_metrics():
    with pytest.raises(ValueError, match="finite model-selection metric"):
        _primary_score("regression", {"r2": None, "mae": None})


def test_candidate_models_match_problem_type():
    classification = _make_candidates("classification", seed=42)
    regression = _make_candidates("regression", seed=42)

    assert "logistic_regression" in classification
    assert "ridge" not in classification
    assert "ridge" in regression
    assert "logistic_regression" not in regression


def test_optuna_tpe_trial_search_runs_and_returns_cv_result():
    optuna = pytest.importorskip("optuna")
    X_values, y_values = make_classification(
        n_samples=60,
        n_features=5,
        n_informative=3,
        n_redundant=0,
        random_state=17,
    )
    X = pd.DataFrame(X_values, columns=[f"feature_{i}" for i in range(5)])
    y = pd.Series(y_values)

    result = _tune_model(
        model_name="logistic_regression",
        base_estimator=LogisticRegression(max_iter=500),
        task_type="classification",
        X_train=X,
        y_train=y,
        seed=17,
        tuning_config={
            "n_trials": 2,
            "cv_folds": 3,
            "search_spaces": {
                "logistic_regression": {
                    "C": {"type": "float", "low": 0.1, "high": 2.0},
                    "solver": {"type": "categorical", "choices": ["lbfgs", "liblinear"]},
                }
            },
        },
        mlflow=None,
    )

    assert result["status"] == "completed"
    assert result["model"] == "logistic_regression"
    assert result["cv_folds"] == 3
    assert len(result["best_params"]) == 2
    assert np.isfinite(result["cv_mean_score"])
    assert result["n_trials_completed"] >= 1
