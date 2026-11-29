from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing that is fitted only on the training fold/partition.

    Keep this transformer inside an sklearn Pipeline when using cross-validation
    so imputation, scaling, and encoding are refitted independently per fold.
    """
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("No usable feature columns were selected.")

    numeric_features = frame.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [
        column for column in frame.columns if column not in numeric_features
    ]

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    if not transformers:
        raise ValueError("No usable feature columns were selected.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
