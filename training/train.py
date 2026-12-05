"""Part B training, hyperparameter selection, model saving, and prediction export.

Fits all four model families (ridge, svr_rbf, xgboost, mlp) across the three
feature sets (7, 13, 14) defined in data/protocol.json:
  - Fit preprocessing and model weights strictly on split == "train".
  - Select hyperparameters strictly by validation MAE (split == "validation").
  - Evaluate selected models on split == "development" for supplementary reporting.
  - Never inspect or tune on split == "final".

Usage, from the repository root:
  python -m training.train
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metrics import all_metrics
from training.data import DATA_DIR, PRED_COLUMNS, ROOT, load_feature_frame, load_protocol
from training.models import MODEL_REGISTRY

ARTIFACTS_DIR = ROOT / "training" / "artifacts"
PRED_OUT = ROOT / "results" / "predictions" / "models.csv"
TABLES_DIR = ROOT / "results" / "tables"

MODEL_FAMILIES = ["ridge", "svr_rbf", "xgboost", "mlp"]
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


def format_predictions(df, y_pred, model_name, feature_set):
    out = df[["feature_date", "target_date", "split", "target_bps"]].copy()
    out = out.rename(columns={"target_bps": "y_true"})
    out["model"] = model_name
    out["feature_set"] = str(feature_set)
    out["y_pred"] = np.asarray(y_pred, dtype=np.float64)
    return out[PRED_COLUMNS]


def run_training(data_dir=DATA_DIR, artifacts_dir=ARTIFACTS_DIR, pred_out=PRED_OUT,
                 tables_dir=TABLES_DIR, models=None):
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    pred_out = Path(pred_out)
    tables_dir = Path(tables_dir)

    protocol = load_protocol(data_dir)
    feature_sets = list(protocol["feature_sets"].keys())
    model_names = list(MODEL_FAMILIES if models is None else models)

    all_preds = []
    all_trials = []
    selection_rows = []
    manifest_models = []

    t_start = time.perf_counter()
    for fs in feature_sets:
        df, feature_cols = load_feature_frame(fs, data_dir=data_dir)
        if (df["split"] == "final").any():
            raise SystemExit("Refusing to train on data containing 'final' split rows.")

        tr = df[df["split"] == "train"]
        va = df[df["split"] == "validation"]
        dv = df[df["split"] == "development"]

        X_train = tr[feature_cols].to_numpy(dtype=np.float64)
        y_train = tr["target_bps"].to_numpy(dtype=np.float64)
        X_val = va[feature_cols].to_numpy(dtype=np.float64)
        y_val = va["target_bps"].to_numpy(dtype=np.float64)
        X_dev = dv[feature_cols].to_numpy(dtype=np.float64)
        y_dev = dv["target_bps"].to_numpy(dtype=np.float64)
        X_all = df[feature_cols].to_numpy(dtype=np.float64)

        for model_name in model_names:
            t0 = time.perf_counter()
            best_model, best_params, val_m, trials = tune_and_select(
                model_name, feature_cols, X_train, y_train, X_val, y_val
            )
            for row in trials:
                row["feature_set"] = str(fs)
            all_trials.extend(trials)

            # Evaluate supplementary metrics strictly after selection
            train_m = all_metrics(y_train, best_model.predict(X_train))
            dev_m = all_metrics(y_dev, best_model.predict(X_dev))
            y_pred_all = best_model.predict(X_all)

            # Save fitted model artifact
            rel_artifact = Path(f"{model_name}_{fs}")
            save_dir = artifacts_dir / rel_artifact
            best_model.save(save_dir)

            all_preds.append(format_predictions(df, y_pred_all, model_name, fs))

            sel_row = {
                "model": model_name,
                "feature_set": str(fs),
                "train_mae": train_m["mae"],
                "val_mae": val_m["mae"],
                "val_rmse": val_m["rmse"],
                "val_bias": val_m["bias"],
                "dev_mae": dev_m["mae"],
                "dev_rmse": dev_m["rmse"],
                "dev_bias": dev_m["bias"],
                "params_json": json.dumps(best_params, sort_keys=True),
            }
            selection_rows.append(sel_row)
            manifest_models.append({
                "model": model_name,
                "feature_set": str(fs),
                "artifact_dir": str(rel_artifact),
                "feature_names": feature_cols,
                "params": best_params,
                "train_mae": train_m["mae"],
                "validation": val_m,
                "development": dev_m,
            })

            elapsed = time.perf_counter() - t0
            print(
                f"[{model_name:8s} | fs={fs:>2s}] "
                f"train_mae={train_m['mae']:6.2f}  "
                f"val_mae={val_m['mae']:6.2f}  "
                f"dev_mae={dev_m['mae']:6.2f}  "
                f"({len(trials)} trials, {elapsed:.1f}s)",
                flush=True,
            )

    # Identify single frozen primary model by lowest validation MAE
    primary = min(manifest_models, key=lambda entry: entry["validation"]["mae"])
    for entry in manifest_models:
        entry["is_primary"] = (
            entry["model"] == primary["model"] and entry["feature_set"] == primary["feature_set"]
        )

    selection_df = pd.DataFrame(selection_rows).sort_values("val_mae").reset_index(drop=True)
    trials_df = pd.DataFrame(all_trials)
    preds_df = pd.concat(all_preds, ignore_index=True)

    pred_out.parent.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    preds_df.to_csv(pred_out, index=False)
    selection_df.to_csv(tables_dir / "part_b_selection.csv", index=False, float_format="%.4f")
    trials_df.to_csv(tables_dir / "part_b_tuning_log.csv", index=False, float_format="%.4f")

    manifest = {
        "selection_split": "validation",
        "selection_metric": "mae",
        "primary_model": {
            "model": primary["model"],
            "feature_set": primary["feature_set"],
            "artifact_dir": primary["artifact_dir"],
            "validation_mae": primary["validation"]["mae"],
            "development_mae": primary["development"]["mae"],
            "params": primary["params"],
        },
        "models": manifest_models,
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    total_sec = time.perf_counter() - t_start
    print(f"\nPrimary frozen model (lowest validation MAE): {primary['model']} [{primary['feature_set']}] "
          f"(val_mae={primary['validation']['mae']:.4f}, dev_mae={primary['development']['mae']:.4f})")
    print(f"Wrote {len(preds_df)} prediction rows to {pred_out}")
    print(f"Saved {len(manifest_models)} model artifacts to {artifacts_dir} in {total_sec:.1f}s")
    return manifest, selection_df, preds_df


def main():
    ap = argparse.ArgumentParser(description="Train and select Part B models (ridge, svr_rbf, xgboost, mlp).")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--artifacts-dir", default=ARTIFACTS_DIR)
    ap.add_argument("--out", default=PRED_OUT)
    ap.add_argument("--tables-dir", default=TABLES_DIR)
    ap.add_argument("--models", nargs="+", choices=MODEL_FAMILIES, default=None,
                    help="Optional subset of model families to run.")
    args = ap.parse_args()
    run_training(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        pred_out=args.out,
        tables_dir=args.tables_dir,
        models=args.models,
    )


if __name__ == "__main__":
    main()
