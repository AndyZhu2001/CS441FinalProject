"""Original search grids and validation-MAE selection, extracted unchanged."""
import itertools
import json
import time
import numpy as np
from evaluation.metrics import all_metrics
from training.models import MODEL_REGISTRY
MLP_SEEDS = [441, 442, 443, 444, 445]

def build_search_grid(model_name):
    """Return compact, well-regularized hyperparameter grids suited for N=3,462."""
    if model_name == "ridge":
        grid = []
        for feature_mode, log_target, alpha in itertools.product(
            ["raw", "log_pos"],
            [False, True],
            [0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
        ):
            grid.append({
                "feature_mode": feature_mode,
                "log_target": log_target,
                "alpha": alpha,
            })
        return grid

    if model_name == "svr_rbf":
        grid = []
        for feature_mode, log_target, C, gamma, epsilon in itertools.product(
            ["log_pos", "raw"],
            [True, False],
            [0.1, 0.5, 1.0, 3.0, 10.0],
            ["scale", 0.01, 0.03, 0.1],
            [0.02, 0.08],
        ):
            grid.append({
                "feature_mode": feature_mode,
                "log_target": log_target,
                "C": C,
                "gamma": gamma,
                "epsilon": epsilon,
            })
        return grid

    if model_name == "xgboost":
        grid = []
        for target_mode, max_depth, min_child_weight, reg_lambda, reg_alpha in itertools.product(
            ["raw_l1", "log_l1", "log_l2"],
            [2, 3, 4],
            [15, 40],
            [2.0, 10.0],
            [0.0, 1.0],
        ):
            grid.append({
                "target_mode": target_mode,
                "max_depth": max_depth,
                "min_child_weight": min_child_weight,
                "reg_lambda": reg_lambda,
                "reg_alpha": reg_alpha,
                "learning_rate": 0.03,
                "subsample": 0.75,
                "colsample_bytree": 0.8,
                "n_estimators": 1000,
                "early_stopping_rounds": 40,
                "seed": 441,
            })
        return grid

    if model_name == "mlp":
        grid = []
        for target_mode, hidden_dims, weight_decay, residual_linear in itertools.product(
            ["log_l1", "log_l2", "raw_l1"],
            [(32,), (64, 32)],
            [1e-3, 1e-2],
            [True, False],
        ):
            grid.append({
                "feature_mode": "log_pos",
                "target_mode": target_mode,
                "hidden_dims": list(hidden_dims),
                "dropout": 0.15,
                "weight_decay": weight_decay,
                "lr": 3e-3,
                "batch_size": 256,
                "max_epochs": 250,
                "patience": 25,
                "residual_linear": residual_linear,
                "seeds": MLP_SEEDS,
            })
        # Also evaluate raw features with the linear-skip MLP for fair comparison
        for target_mode, hidden_dims in itertools.product(["log_l1", "raw_l1"], [(32,), (64, 32)]):
            grid.append({
                "feature_mode": "raw",
                "target_mode": target_mode,
                "hidden_dims": list(hidden_dims),
                "dropout": 0.15,
                "weight_decay": 1e-2,
                "lr": 3e-3,
                "batch_size": 256,
                "max_epochs": 250,
                "patience": 25,
                "residual_linear": True,
                "seeds": MLP_SEEDS,
            })
        return grid

    raise ValueError(f"Unknown model family: {model_name!r}")

def tune_and_select(model_name, feature_names, X_train, y_train, X_val, y_val, grid=None):
    """Fit every candidate on train only and select the lowest validation MAE."""
    cls = MODEL_REGISTRY[model_name]
    candidates = build_search_grid(model_name) if grid is None else list(grid)

    best_model = None
    best_params = None
    best_val_metrics = None
    trial_logs = []

    for trial_idx, params in enumerate(candidates):
        t0 = time.perf_counter()
        model = cls(feature_names, params)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        val_pred = model.predict(X_val)
        val_m = all_metrics(y_val, val_pred)
        train_m = all_metrics(y_train, model.predict(X_train))
        elapsed = time.perf_counter() - t0

        extra = {}
        if model_name == "xgboost":
            extra["best_iteration"] = model.best_iteration_
        elif model_name == "mlp":
            extra["best_epochs"] = model.best_epochs_

        trial_logs.append({
            "trial": trial_idx,
            "model": model_name,
            "params_json": json.dumps(params, sort_keys=True),
            "train_mae": train_m["mae"],
            "val_mae": val_m["mae"],
            "val_rmse": val_m["rmse"],
            "val_bias": val_m["bias"],
            "elapsed_sec": elapsed,
            "extra_json": json.dumps(extra, sort_keys=True),
        })

        if best_val_metrics is None or val_m["mae"] < best_val_metrics["mae"]:
            best_model = model
            best_params = dict(params)
            best_val_metrics = dict(val_m)

    return best_model, best_params, best_val_metrics, trial_logs
