from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


def compare_data(reference: pd.DataFrame, current: pd.DataFrame, threshold: float = 0.05) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    common_columns = [column for column in reference.columns if column in current.columns]
    for column in common_columns:
        ref = reference[column].dropna()
        cur = current[column].dropna()
        if len(ref) < 2 or len(cur) < 2:
            results.append({"feature": column, "method": "insufficient_data", "p_value": None, "drift_detected": None})
            continue
        if pd.api.types.is_numeric_dtype(ref) and pd.api.types.is_numeric_dtype(cur):
            statistic, p_value = ks_2samp(ref.astype(float), cur.astype(float))
            method = "kolmogorov_smirnov"
        else:
            ref_counts = ref.astype(str).value_counts()
            cur_counts = cur.astype(str).value_counts()
            categories = sorted(set(ref_counts.index) | set(cur_counts.index))
            observed = np.array([[ref_counts.get(key, 0), cur_counts.get(key, 0)] for key in categories], dtype=float)
            try:
                statistic, p_value, _, _ = chi2_contingency(observed)
            except ValueError:
                p_value = 1.0
            method = "chi_square"
        results.append({
            "feature": str(column),
            "method": method,
            "p_value": float(p_value),
            "drift_detected": bool(p_value < threshold),
            "reference_rows": int(len(ref)),
            "current_rows": int(len(cur)),
        })
    drifted = [item["feature"] for item in results if item["drift_detected"] is True]
    return {
        "threshold": threshold,
        "features_compared": len(results),
        "drifted_features": drifted,
        "drift_detected": bool(drifted),
        "results": results,
        "interpretation": "A statistical distribution difference is a review signal, not proof that model performance has degraded.",
    }
