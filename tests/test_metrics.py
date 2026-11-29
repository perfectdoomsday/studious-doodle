from mlforge.ml.metrics import evaluate_predictions


def test_classification_metrics():
    result = evaluate_predictions(
        "classification",
        ["no", "yes", "yes"],
        ["no", "no", "yes"],
    )

    assert 0 <= result["accuracy"] <= 1
    assert "f1_weighted" in result
    assert result["confusion_matrix"] == [[1, 0], [1, 1]]


def test_regression_metrics():
    result = evaluate_predictions(
        "regression",
        [1.0, 2.0, 3.0],
        [1.0, 2.5, 2.5],
    )

    assert result["mae"] >= 0
    assert result["rmse"] >= 0
    assert result["r2"] is not None
