import numpy as np
import pytest

from app.evaluate import evaluate_regression


def test_evaluate_regression_returns_metrics():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 1.9, 3.2])
    metrics = evaluate_regression(y_true, y_pred)
    assert set(metrics.keys()) == {"mse", "mae", "rmse", "r2"}
    assert metrics["mse"] >= 0
    assert metrics["mae"] >= 0
    assert metrics["rmse"] == pytest.approx(np.sqrt(metrics["mse"]))
