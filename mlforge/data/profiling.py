from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _sample_values(series: pd.Series, limit: int = 8) -> list[str]:
    return [str(value) for value in series.dropna().astype(str).unique()[:limit]]


def profile_dataset(frame: pd.DataFrame) -> dict[str, Any]:
    columns: list[dict[str, Any]] = []
    for name in frame.columns:
        series = frame[name]
        record: dict[str, Any] = {
            "name": str(name),
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "missing_pct": round(float(series.isna().mean() * 100), 2),
            "unique": int(series.nunique(dropna=True)),
            "unique_pct": round(float(series.nunique(dropna=True) / max(len(series), 1) * 100), 2),
            "sample_values": _sample_values(series),
        }
        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce")
            record["mean"] = _finite_or_none(numeric.mean())
            record["std"] = _finite_or_none(numeric.std())
            record["min"] = _finite_or_none(numeric.min())
            record["median"] = _finite_or_none(numeric.median())
            record["max"] = _finite_or_none(numeric.max())
            q1, q3 = numeric.quantile([0.25, 0.75]).tolist()
            iqr = q3 - q1
            record["iqr_outliers"] = int(((numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)).sum()) if pd.notna(iqr) else 0
        columns.append(record)
    numeric = frame.select_dtypes(include=np.number)
    correlation = numeric.corr(numeric_only=True).round(4).replace({np.nan: None}).to_dict() if numeric.shape[1] else {}
    return {
        "rows": int(frame.shape[0]),
        "columns_count": int(frame.shape[1]),
        "memory_mb": round(float(frame.memory_usage(deep=True).sum() / (1024**2)), 3),
        "duplicate_rows": int(frame.duplicated().sum()),
        "columns": columns,
        "correlation": correlation,
    }


def _finite_or_none(value: Any) -> float | None:
    if pd.isna(value) or not np.isfinite(value):
        return None
    return round(float(value), 6)


def quality_report(frame: pd.DataFrame) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    for name in frame.columns:
        series = frame[name]
        missing_pct = float(series.isna().mean() * 100)
        if missing_pct > 0:
            severity = "high" if missing_pct >= 40 else "medium" if missing_pct >= 10 else "low"
            issues.append({"severity": severity, "column": str(name), "type": "missing_values", "detail": f"{missing_pct:.1f}% missing values"})
        unique = int(series.nunique(dropna=True))
        if unique <= 1:
            issues.append({"severity": "high", "column": str(name), "type": "constant_column", "detail": "Column has one or zero distinct non-null values."})
        if unique > max(100, int(len(frame) * 0.9)):
            issues.append({"severity": "medium", "column": str(name), "type": "high_cardinality", "detail": "Potential identifier or near-unique feature; review before training."})
        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce")
            if np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
                issues.append({"severity": "high", "column": str(name), "type": "infinite_values", "detail": "Contains positive or negative infinity."})
    duplicates = int(frame.duplicated().sum())
    if duplicates:
        issues.append({"severity": "medium", "column": None, "type": "duplicate_rows", "detail": f"{duplicates} duplicate rows found."})
    return {
        "passed": not any(issue["severity"] == "high" for issue in issues),
        "issue_count": len(issues),
        "issues": issues,
        "notes": [
            "Quality checks are heuristic and do not establish whether a dataset is fit for a particular business use.",
            "Potential target leakage cannot be reliably determined without understanding how each feature is generated.",
            "Review high-cardinality columns; they may be identifiers, but that is not guaranteed.",
        ],
    }
