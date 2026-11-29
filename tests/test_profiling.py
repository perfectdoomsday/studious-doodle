import pandas as pd

from mlforge.data.profiling import profile_dataset, quality_report


def test_profile_reports_dimensions_and_missing_values():
    frame = pd.DataFrame(
        {"age": [20, 30, None], "city": ["A", "B", "A"]}
    )

    result = profile_dataset(frame)

    assert result["rows"] == 3
    assert result["columns_count"] == 2
    age = next(column for column in result["columns"] if column["name"] == "age")
    assert age["missing"] == 1
    assert age["missing_pct"] == 33.33


def test_quality_report_flags_constant_and_missing_columns():
    frame = pd.DataFrame(
        {"constant": [1, 1, 1], "sparse": ["x", None, None]}
    )

    result = quality_report(frame)

    issue_types = {issue["type"] for issue in result["issues"]}
    assert "constant_column" in issue_types
    assert "missing_values" in issue_types
    assert result["passed"] is False
