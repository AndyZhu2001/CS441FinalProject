"""Generate training diagnostics, loss/learning curves, and prediction visualizations for Part B.

Reads frozen configs from training/artifacts/manifest.json, tuning logs from
results/tables/part_b_tuning_log.csv, and predictions from results/predictions/.
Does NOT modify any saved models or prediction files.

Outputs (under results/figures/):
  1. training_curves.png         - Epoch-by-epoch MLP (5 seeds) & round-by-round XGBoost train/val MAE curves
  2. hyperparam_sensitivity.png  - Ridge alpha curve, SVR (C, gamma) heatmap, and Train/Val/Dev gap
  3. feature_ablation.png        - Clean 7 -> 13 -> 14 progression across all 4 models vs baselines/HAR
  4. predictions_diagnostics.png - Time-series forecast vs actual (2020 COVID & 2025 shock) + scatter & residuals

Usage, from the repository root:
  python -m training.diagnostics
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from xgboost import XGBRegressor

from training.data import DATA_DIR, FeaturePreprocessor, ROOT, load_feature_frame
from training.models import _ResidualMLPNet, _from_target_space, _to_target_space, set_all_seeds

FIGURES_DIR = ROOT / "results" / "figures"
MANIFEST_PATH = ROOT / "training" / "artifacts" / "manifest.json"
TABLES_DIR = ROOT / "results" / "tables"
PRED_DIR = ROOT / "results" / "predictions"


def trace_mlp_learning_curves(entry, df, feature_cols):
    """Re-run the selected MLP config for full max_epochs to record train & val MAE (bps) per epoch."""
    torch.set_num_threads(1)
    p = entry["params"]
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "validation"]

    pp = FeaturePreprocessor(feature_cols, mode=p["feature_mode"])
    X_tr = pp.fit_transform(tr[feature_cols].to_numpy(dtype=np.float64))
    X_va = pp.transform(va[feature_cols].to_numpy(dtype=np.float64))
    y_tr_bps = tr["target_bps"].to_numpy(dtype=np.float64)
    y_va_bps = va["target_bps"].to_numpy(dtype=np.float64)

    log_target = p["target_mode"].startswith("log_")
    loss_type = "l1" if p["target_mode"].endswith("_l1") else "l2"
    yt_tr = _to_target_space(y_tr_bps, log_target)
    y_mean = float(np.mean(yt_tr))
    y_std = float(np.std(yt_tr)) or 1.0
    yt_scaled = (yt_tr - y_mean) / y_std

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(yt_scaled, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)

    max_epochs = int(p["max_epochs"])
    patience = int(p["patience"])
    batch_size = int(p["batch_size"])
    n = X_tr_t.shape[0]

    train_curves = []
    val_curves = []
    best_epochs = []

    for seed in p["seeds"]:
        set_all_seeds(int(seed))
        net = _ResidualMLPNet(
            in_dim=X_tr_t.shape[1],
            hidden_dims=tuple(p["hidden_dims"]),
            dropout=float(p["dropout"]),
            residual_linear=bool(p["residual_linear"]),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
        loss_fn = nn.L1Loss() if loss_type == "l1" else nn.MSELoss()
        gen = torch.Generator().manual_seed(int(seed))

        tr_hist, va_hist = [], []
        best_val = float("inf")
        best_ep = 1
        no_imp = 0
        stopped_ep = None

        for ep in range(1, max_epochs + 1):
            net.train()
            perm = torch.randperm(n, generator=gen)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                loss = loss_fn(net(X_tr_t[idx]), y_tr_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=2.0)
                opt.step()

            net.eval()
            with torch.no_grad():
                tr_pred = _from_target_space(net(X_tr_t).numpy() * y_std + y_mean, log_target)
                va_pred = _from_target_space(net(X_va_t).numpy() * y_std + y_mean, log_target)
            tr_mae = float(np.mean(np.abs(tr_pred - y_tr_bps)))
            va_mae = float(np.mean(np.abs(va_pred - y_va_bps)))
            tr_hist.append(tr_mae)
            va_hist.append(va_mae)

            if stopped_ep is None:
                if va_mae < best_val - 1e-5:
                    best_val = va_mae
                    best_ep = ep
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= patience:
                        stopped_ep = ep

        train_curves.append(tr_hist)
        val_curves.append(va_hist)
        best_epochs.append(best_ep)

    return np.array(train_curves), np.array(val_curves), best_epochs


def trace_xgb_learning_curves(entry, df, feature_cols):
    """Re-run the selected XGBoost config without early stopping to record full bps MAE curve."""
    p = entry["params"]
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "validation"]
    X_tr = tr[feature_cols].to_numpy(dtype=np.float64)
    y_tr_bps = tr["target_bps"].to_numpy(dtype=np.float64)
    X_va = va[feature_cols].to_numpy(dtype=np.float64)
    y_va_bps = va["target_bps"].to_numpy(dtype=np.float64)

    log_target = p["target_mode"].startswith("log_")
    obj = "reg:absoluteerror" if p["target_mode"].endswith("_l1") else "reg:squarederror"
    y_tr = _to_target_space(y_tr_bps, log_target)
    y_va = _to_target_space(y_va_bps, log_target)

    # First get exact best_iteration under early stopping
    m_es = XGBRegressor(
        n_estimators=int(p["n_estimators"]),
        learning_rate=float(p["learning_rate"]),
        max_depth=int(p["max_depth"]),
        min_child_weight=float(p["min_child_weight"]),
        subsample=float(p["subsample"]),
        colsample_bytree=float(p["colsample_bytree"]),
        reg_alpha=float(p["reg_alpha"]),
        reg_lambda=float(p["reg_lambda"]),
        objective=obj,
        eval_metric="mae",
        tree_method="hist",
        n_jobs=4,
        random_state=int(p["seed"]),
        early_stopping_rounds=int(p["early_stopping_rounds"]),
    )
    m_es.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    best_iter = int(m_es.best_iteration) + 1  # 1-based round count

    # Trace up to max(300, best_iter + 150) rounds so we can see post-optimum overfitting clearly
    total_rounds = min(int(p["n_estimators"]), max(300, best_iter + 150))
    m_full = XGBRegressor(
        n_estimators=total_rounds,
        learning_rate=float(p["learning_rate"]),
        max_depth=int(p["max_depth"]),
        min_child_weight=float(p["min_child_weight"]),
        subsample=float(p["subsample"]),
        colsample_bytree=float(p["colsample_bytree"]),
        reg_alpha=float(p["reg_alpha"]),
        reg_lambda=float(p["reg_lambda"]),
        objective=obj,
        eval_metric="mae",
        tree_method="hist",
        n_jobs=4,
        random_state=int(p["seed"]),
    )
    m_full.fit(X_tr, y_tr, verbose=False)

    rounds = list(range(5, total_rounds + 1, 5))
    tr_maes, va_maes = [], []
    for r in rounds:
        p_tr = _from_target_space(m_full.predict(X_tr, iteration_range=(0, r)), log_target)
        p_va = _from_target_space(m_full.predict(X_va, iteration_range=(0, r)), log_target)
        tr_maes.append(float(np.mean(np.abs(p_tr - y_tr_bps))))
        va_maes.append(float(np.mean(np.abs(p_va - y_va_bps))))
    return np.array(rounds), np.array(tr_maes), np.array(va_maes), best_iter


def plot_training_curves(manifest, df14, cols14):
    mlp_entry = next(m for m in manifest["models"] if m["model"] == "mlp" and m["feature_set"] == "14")
    xgb_entry = next(m for m in manifest["models"] if m["model"] == "xgboost" and m["feature_set"] == "14")

    tr_mlp, va_mlp, best_eps = trace_mlp_learning_curves(mlp_entry, df14, cols14)
    rounds, tr_xgb, va_xgb, best_iter = trace_xgb_learning_curves(xgb_entry, df14, cols14)

    # Save exact epoch-by-epoch (MLP) and round-by-round (XGBoost) loss histories to CSV
    hist_rows = []
    for seed_idx, seed in enumerate(mlp_entry["params"]["seeds"]):
        for ep_idx in range(tr_mlp.shape[1]):
            hist_rows.append({
                "model": "mlp",
                "feature_set": "14",
                "seed": int(seed),
                "step_unit": "epoch",
                "step": ep_idx + 1,
                "train_mae": float(tr_mlp[seed_idx, ep_idx]),
                "val_mae": float(va_mlp[seed_idx, ep_idx]),
                "best_step": int(best_eps[seed_idx]),
            })
    for r_idx, r in enumerate(rounds):
        hist_rows.append({
            "model": "xgboost",
            "feature_set": "14",
            "seed": int(xgb_entry["params"]["seed"]),
            "step_unit": "boosting_round",
            "step": int(r),
            "train_mae": float(tr_xgb[r_idx]),
            "val_mae": float(va_xgb[r_idx]),
            "best_step": int(best_iter),
        })
    hist_out = TABLES_DIR / "training_loss_history.csv"
    pd.DataFrame(hist_rows).to_csv(hist_out, index=False, float_format="%.4f")
    print(f"wrote {len(hist_rows)} rows to {hist_out.relative_to(ROOT)}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel 1: MLP
    ax = axes[0]
    epochs = np.arange(1, tr_mlp.shape[1] + 1)
    max_show = min(len(epochs), max(best_eps) + 60)
    ep_s = epochs[:max_show]
    for i in range(tr_mlp.shape[0]):
        ax.plot(ep_s, tr_mlp[i, :max_show], color="#4C72B0", alpha=0.22, lw=1.0)
        ax.plot(ep_s, va_mlp[i, :max_show], color="#DD8452", alpha=0.22, lw=1.0)
    ax.plot(ep_s, tr_mlp[:, :max_show].mean(axis=0), color="#4C72B0", lw=2.3, label="Train MAE (5-seed mean)")
    ax.plot(ep_s, va_mlp[:, :max_show].mean(axis=0), color="#DD8452", lw=2.3, label="Validation MAE (5-seed mean)")
    mean_best = float(np.mean(best_eps))
    ax.axvline(mean_best, color="#55A868", ls="--", lw=1.6,
               label=f"Early stop avg (ep {mean_best:.0f}, range {min(best_eps)}-{max(best_eps)})")
    ax.axhline(46.52, color="gray", ls=":", lw=1.2, label="baseline_mean5 val MAE (46.52)")
    ax.set_title("MLP [14] Learning Curves (L1 Loss, 5 Seeds)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE (bps)")
    ax.set_ylim(34, 52)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # Panel 2: XGBoost
    ax = axes[1]
    ax.plot(rounds, tr_xgb, color="#4C72B0", lw=2.3, label="Train MAE (bps)")
    ax.plot(rounds, va_xgb, color="#DD8452", lw=2.3, label="Validation MAE (bps)")
    ax.axvline(best_iter, color="#55A868", ls="--", lw=1.6,
               label=f"Early stop (round {best_iter})")
    ax.axhline(46.52, color="gray", ls=":", lw=1.2, label="baseline_mean5 val MAE (46.52)")
    ax.set_title("XGBoost [14] Learning Curves (log-L2, depth=3)")
    ax.set_xlabel("Boosting Rounds (Trees)")
    ax.set_ylabel("MAE (bps)")
    ax.set_ylim(32, 54)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    out = FIGURES_DIR / "training_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT)} (MLP best epochs={best_eps}, XGB best round={best_iter})")


def plot_hyperparam_sensitivity(manifest):
    trials = pd.read_csv(TABLES_DIR / "part_b_tuning_log.csv", dtype={"feature_set": str})
    parsed = trials["params_json"].apply(json.loads)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel 1: Ridge alpha sensitivity on fs=14
    ax = axes[0]
    r14 = trials[(trials["model"] == "ridge") & (trials["feature_set"] == "14")].copy()
    r14["alpha"] = [p["alpha"] for p in parsed.loc[r14.index]]
    r14["log_target"] = [p["log_target"] for p in parsed.loc[r14.index]]
    r14["feature_mode"] = [p["feature_mode"] for p in parsed.loc[r14.index]]
    for (fm, lt), g in r14.groupby(["feature_mode", "log_target"]):
        g = g.sort_values("alpha")
        lbl = f"{fm}, {'log(y)' if lt else 'raw y'}"
        ax.plot(g["alpha"], g["val_mae"], marker="o", lw=1.8, label=lbl)
    ax.set_xscale("log")
    ax.set_title("Ridge [14]: Validation MAE vs alpha")
    ax.set_xlabel("Regularization alpha (log scale)")
    ax.set_ylabel("Validation MAE (bps)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 2: SVR (C, gamma) heatmap on fs=14 (log_pos, raw std y, eps=0.02)
    ax = axes[1]
    s14 = trials[(trials["model"] == "svr_rbf") & (trials["feature_set"] == "14")].copy()
    s14_p = parsed.loc[s14.index]
    s14["feature_mode"] = [p["feature_mode"] for p in s14_p]
    s14["log_target"] = [p["log_target"] for p in s14_p]
    s14["C"] = [p["C"] for p in s14_p]
    s14["gamma"] = [str(p["gamma"]) for p in s14_p]
    s14["epsilon"] = [p["epsilon"] for p in s14_p]
    sub = s14[(s14["feature_mode"] == "log_pos") & (~s14["log_target"]) & (s14["epsilon"] == 0.02)]
    piv = sub.pivot(index="gamma", columns="C", values="val_mae").reindex(["0.01", "0.03", "scale", "0.1"])
    im = ax.imshow(piv.to_numpy(), cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([str(c) for c in piv.columns])
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color="white" if val > piv.to_numpy().mean() else "black", fontsize=8)
    ax.set_title("RBF SVR [14]: Val MAE (log_pos, eps=0.02)")
    ax.set_xlabel("C (regularization)")
    ax.set_ylabel("gamma (kernel width)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Val MAE (bps)")

    # Panel 3: Train vs Val vs Dev generalization gap for the 4 selected [14] models
    ax = axes[2]
    m14 = [m for m in manifest["models"] if m["feature_set"] == "14"]
    order = ["ridge", "svr_rbf", "xgboost", "mlp"]
    m14 = sorted(m14, key=lambda x: order.index(x["model"]))
    x = np.arange(len(order))
    w = 0.25
    tr_v = [m["train_mae"] for m in m14]
    va_v = [m["validation"]["mae"] for m in m14]
    dv_v = [m["development"]["mae"] for m in m14]
    b1 = ax.bar(x - w, tr_v, width=w, label="Train (2005-18)", color="#4C72B0")
    b2 = ax.bar(x, va_v, width=w, label="Validation (2019-21)", color="#DD8452")
    b3 = ax.bar(x + w, dv_v, width=w, label="Development (2022-25)", color="#55A868")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m} [14]" for m in order])
    ax.set_ylim(30, 44)
    ax.set_ylabel("MAE (bps)")
    ax.set_title("Generalization Check: Train vs Val vs Dev")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    out = FIGURES_DIR / "hyperparam_sensitivity.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT)}")


def plot_feature_ablation():
    comp = pd.read_csv(TABLES_DIR / "comparison.csv", dtype={"feature_set": str})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    fs_order = ["7", "13", "14"]
    models = ["ridge", "svr_rbf", "xgboost", "mlp"]
    colors = {"ridge": "#4C72B0", "svr_rbf": "#8172B3", "xgboost": "#55A868", "mlp": "#C44E52"}

    for ax, split, title in zip(
        axes,
        ["validation", "development"],
        ["Validation (2019-2021): Feature-Set Progression", "Development (2022-2025): Feature-Set Progression"],
    ):
        s = comp[comp["split"] == split]
        for m in models:
            sub = s[(s["model"] == m) & (s["feature_set"].isin(fs_order))].set_index("feature_set").reindex(fs_order)
            ax.plot(fs_order, sub["mae"], marker="o", lw=2.2, ms=7, label=m, color=colors[m])
        b5 = float(s[s["model"] == "baseline_mean5"]["mae"].iloc[0])
        hlog = float(s[s["model"] == "har_log"]["mae"].iloc[0])
        hvix = float(s[s["model"] == "har_vix"]["mae"].iloc[0])
        ax.axhline(b5, color="black", ls="--", lw=1.4, label=f"baseline_mean5 ({b5:.2f})")
        ax.axhline(hlog, color="gray", ls=":", lw=1.4, label=f"har_log ({hlog:.2f})")
        ax.axhline(hvix, color="#CCB974", ls="-.", lw=1.4, label=f"har_vix ({hvix:.2f})")
        ax.set_title(title)
        ax.set_xlabel("Feature Set (7: SPY hist -> 13: +Tech/Vol -> 14: +VIX)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("MAE (bps), lower is better")

    fig.tight_layout()
    out = FIGURES_DIR / "feature_ablation.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT)}")


def plot_predictions_diagnostics():
    base = pd.read_csv(PRED_DIR / "baselines.csv", parse_dates=["target_date"], dtype={"feature_set": str})
    mods = pd.read_csv(PRED_DIR / "models.csv", parse_dates=["target_date"], dtype={"feature_set": str})

    mlp14 = mods[(mods["model"] == "mlp") & (mods["feature_set"] == "14")].sort_values("target_date")
    b5 = base[base["model"] == "baseline_mean5"].sort_values("target_date")
    m = mlp14.merge(b5[["target_date", "y_pred"]], on="target_date", suffixes=("_mlp", "_b5"))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))

    # Top-left: 2020 COVID crisis zoom (Validation)
    ax = axes[0, 0]
    w20 = m[(m["target_date"] >= "2020-01-01") & (m["target_date"] <= "2020-12-31")]
    ax.plot(w20["target_date"], w20["y_true"], color="#AAAAAA", lw=1.0, alpha=0.85, label="Actual target_bps")
    ax.plot(w20["target_date"], w20["y_pred_b5"], color="#4C72B0", lw=1.3, alpha=0.8, label="baseline_mean5 (MAE 69.4)")
    ax.plot(w20["target_date"], w20["y_pred_mlp"], color="#C44E52", lw=1.6, label="mlp [14] (MAE 56.1)")
    ax.set_title("2020 COVID Regime (Validation): Actual vs Forecast")
    ax.set_ylabel("Next-day range (bps)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Top-right: 2025 shock zoom (Development)
    ax = axes[0, 1]
    w25 = m[(m["target_date"] >= "2025-01-01") & (m["target_date"] <= "2025-12-31")]
    ax.plot(w25["target_date"], w25["y_true"], color="#AAAAAA", lw=1.0, alpha=0.85, label="Actual target_bps")
    ax.plot(w25["target_date"], w25["y_pred_b5"], color="#4C72B0", lw=1.3, alpha=0.8, label="baseline_mean5 (MAE 45.9)")
    ax.plot(w25["target_date"], w25["y_pred_mlp"], color="#C44E52", lw=1.6, label="mlp [14] (MAE 37.2)")
    ax.set_title("2025 Volatility Shock (Development): Actual vs Forecast")
    ax.set_ylabel("Next-day range (bps)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Bottom-left: Predicted vs Actual scatter on Development
    ax = axes[1, 0]
    dev = m[m["split"] == "development"]
    ax.scatter(dev["y_pred_mlp"], dev["y_true"], s=12, alpha=0.4, color="#C44E52", edgecolors="none")
    lim = 500
    ax.plot([0, lim], [0, lim], "k--", lw=1.2, label="Perfect forecast (y = x)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_title("Development (2022-2025): mlp [14] Predicted vs Actual")
    ax.set_xlabel("Predicted range (bps)")
    ax.set_ylabel("Actual range (bps)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Bottom-right: Residual distribution on Development
    ax = axes[1, 1]
    err_mlp = dev["y_pred_mlp"] - dev["y_true"]
    err_b5 = dev["y_pred_b5"] - dev["y_true"]
    bins = np.linspace(-250, 200, 55)
    ax.hist(err_b5, bins=bins, alpha=0.45, color="#4C72B0", label=f"baseline_mean5 (bias {err_b5.mean():+.1f}, MAE {err_b5.abs().mean():.1f})")
    ax.hist(err_mlp, bins=bins, alpha=0.55, color="#C44E52", label=f"mlp [14] (bias {err_mlp.mean():+.1f}, MAE {err_mlp.abs().mean():.1f})")
    ax.axvline(0.0, color="black", ls="--", lw=1.2)
    ax.set_title("Development Residual Distribution (y_pred - y_true)")
    ax.set_xlabel("Forecast Error (bps)")
    ax.set_ylabel("Trading Days")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = FIGURES_DIR / "predictions_diagnostics.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT)}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text())
    df14, cols14 = load_feature_frame("14", data_dir=DATA_DIR)

    plot_training_curves(manifest, df14, cols14)
    plot_hyperparam_sensitivity(manifest)
    plot_feature_ablation()
    plot_predictions_diagnostics()


if __name__ == "__main__":
    main()
