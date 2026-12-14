"""Point metrics in basis points. All functions take arrays of equal length."""

import numpy as np


def _arrays(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("empty input")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("non-finite values in input")
    return y_true, y_pred


def mae(y_true, y_pred):
    y_true, y_pred = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(y_pred - y_true)))


def rmse(y_true, y_pred):
    y_true, y_pred = _arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def bias(y_true, y_pred):
    """Mean of (prediction - truth). Positive = over-prediction."""
    y_true, y_pred = _arrays(y_true, y_pred)
    return float(np.mean(y_pred - y_true))


def rel_mae_improvement(mae_model, mae_reference):
    """1 - MAE(model) / MAE(reference). 0.05 means 5% lower error."""
    if mae_reference <= 0:
        raise ValueError("reference MAE must be positive")
    return float(1.0 - mae_model / mae_reference)


def all_metrics(y_true, y_pred):
    return {
        "n": int(len(np.asarray(y_true))),
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "bias": bias(y_true, y_pred),
    }
