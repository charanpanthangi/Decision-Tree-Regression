"""Evaluation metrics for regression tasks."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_regression(y_true, y_pred) -> Dict[str, float]:
    """
    Compute common regression metrics.

    Parameters
    ----------
    y_true, y_pred:
        Ground truth targets and predicted values.

    Returns
    -------
    Dict[str, float]
        Dictionary containing MSE, MAE, RMSE and R2.
    """

    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)

    return {"mse": mse, "mae": mae, "rmse": rmse, "r2": r2}
