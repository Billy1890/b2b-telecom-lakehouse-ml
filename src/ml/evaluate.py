from __future__ import annotations

import numpy as np
import pandas as pd


def compute_forecast_metrics(actual: np.ndarray | pd.Series, predicted: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute enterprise forecasting metrics (MAE, WAPE, RMSE, Bias)."""
    y_true = np.asarray(actual, dtype=np.float64)
    y_pred = np.asarray(predicted, dtype=np.float64)

    abs_err = np.abs(y_true - y_pred)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    total_actual = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(abs_err) / total_actual) if total_actual > 0 else 0.0
    bias_pct = float(np.sum(y_pred - y_true) / total_actual) if total_actual > 0 else 0.0

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "wape_pct": round(wape * 100.0, 3),
        "bias_pct": round(bias_pct * 100.0, 3),
    }


def apply_revenue_floor(
    raw_prediction: float,
    trailing_baseline: float,
    min_floor_pct: float = 0.05,
    enforce_non_negative: bool = True,
) -> float:
    """Enforce strictly positive commercial revenue floors on model outputs."""
    pred = float(raw_prediction)
    if not enforce_non_negative:
        return round(pred, 2)

    floor_value = max(float(trailing_baseline) * float(min_floor_pct), 1.0)
    return round(max(pred, floor_value), 2)