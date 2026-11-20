"""Evaluate prediction files on the validation and development splits.

Reads every CSV in results/predictions/ (shared long format), runs the checks,
selects the reference baseline on the selection split, then writes:

  results/tables/comparison.csv        metrics per split, model and feature set
  results/tables/subperiods.csv        MAE per split, period, model and feature set
  results/tables/paired_intervals.csv  block-bootstrap intervals for the MAE differences
  results/tables/selected_baseline.json
  results/figures/mae_by_model.png
  results/figures/mae_by_period.png

Usage, from the repository root:
  python -m evaluation.evaluate
  python -m evaluation.evaluate --n-boot 200     # quick run while developing
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from evaluation import checks
from evaluation.bootstrap import paired_mae_diff
from evaluation.metrics import all_metrics, rel_mae_improvement

ROOT = Path(__file__).resolve().parents[1]
RULES = json.loads((Path(__file__).parent / "rules.json").read_text())
PRED_DIR = ROOT / "results" / "predictions"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"


def load_predictions(pred_dir=PRED_DIR):
    files = sorted(Path(pred_dir).glob("*.csv"))
    if not files:
        raise SystemExit(f"no prediction files in {pred_dir}; run "
                         "`python -m evaluation.placeholder_baselines` first")
    preds = pd.concat(
        [pd.read_csv(f, parse_dates=["feature_date", "target_date"], dtype={"feature_set": str})
         for f in files],
        ignore_index=True,
    )
    print(f"loaded {len(preds)} rows from {len(files)} file(s): {', '.join(f.name for f in files)}")
    return preds


def label(model, feature_set):
    return model if feature_set == "none" else f"{model} [{feature_set}]"


def select_baseline(preds):
    split = RULES["selection_split"]
    cands = RULES["baseline"]["candidates"]
    sub = preds[(preds["split"] == split) & preds["model"].isin(cands)]
    if sub.empty:
        raise SystemExit(f"no baseline candidates {cands} on {split}")
    scores = {m: all_metrics(g["y_true"], g["y_pred"])["mae"] for m, g in sub.groupby("model")}
    best = min(scores, key=scores.get)
    return best, scores


def comparison_table(preds, baseline):
    rows = []
    for split in RULES["report_splits"]:
        s = preds[preds["split"] == split]
        base = s[s["model"] == baseline]
        base_mae = all_metrics(base["y_true"], base["y_pred"])["mae"]
        for (model, fs), g in s.groupby(["model", "feature_set"]):
            m = all_metrics(g["y_true"], g["y_pred"])
            rows.append({"split": split, "model": model, "feature_set": fs, **m,
                         "rel_mae_improvement": rel_mae_improvement(m["mae"], base_mae)})
    out = pd.DataFrame(rows)
    return out.sort_values(["split", "mae"]).reset_index(drop=True)


def period_of(dates, how):
    if how == "year":
        return dates.dt.year.astype(str)
    if how == "quarter":
        return dates.dt.to_period("Q").astype(str)
    raise ValueError(how)


def subperiod_table(preds):
    rows = []
    for split in RULES["report_splits"]:
        s = preds[preds["split"] == split].copy()
        s["period"] = period_of(s["target_date"], RULES["subperiods"][split])
        for (period, model, fs), g in s.groupby(["period", "model", "feature_set"]):
            rows.append({"split": split, "period": period, "model": model, "feature_set": fs,
                         "n": len(g), **{k: v for k, v in all_metrics(g["y_true"], g["y_pred"]).items() if k != "n"}})
    return pd.DataFrame(rows)


def aligned(s, a, b):
    """Join two forecasts on target_date; refuse if their dates differ."""
    ka, kb = set(a["target_date"]), set(b["target_date"])
    if ka != kb:
        raise SystemExit(f"{s}: forecasts cover different target dates ({len(ka ^ kb)} differ)")
    j = a.merge(b, on="target_date", suffixes=("_a", "_b")).sort_values("target_date")
    return j["y_true_a"].to_numpy(), j["y_pred_a"].to_numpy(), j["y_pred_b"].to_numpy()


def paired_table(preds, baseline, bs):
    pairs = []
    for split in RULES["report_splits"]:
        s = preds[preds["split"] == split]
        get = lambda m, fs: s[(s["model"] == m) & (s["feature_set"] == fs)]
        base = get(baseline, "none")
        # every other forecast vs the selected baseline
        for (model, fs), g in s.groupby(["model", "feature_set"]):
            if model == baseline:
                continue
            pairs.append((split, "vs_baseline", label(model, fs), label(baseline, "none"), g, base))
        # feature-set increments within each learned model
        for model in sorted(s.loc[s["feature_set"] != "none", "model"].unique()):
            for new, old in RULES["comparisons"]["feature_set_pairs"]:
                a, b = get(model, new), get(model, old)
                if len(a) and len(b):
                    pairs.append((split, "feature_set", label(model, new), label(model, old), a, b))

    rows = []
    for split, kind, name_a, name_b, a, b in pairs:
        y, pa, pb = aligned(split, a, b)
        r = paired_mae_diff(y, pa, pb, block_length=bs["block_length"], n_boot=bs["n_boot"],
                            ci_level=bs["ci_level"], seed=bs["seed"])
        rows.append({"split": split, "comparison": kind, "a": name_a, "b": name_b, **r,
                     "ci_excludes_zero": r["ci_high"] < 0 or r["ci_low"] > 0})
    return pd.DataFrame(rows)


def figures(comp, sub):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    splits = RULES["report_splits"]

    fig, axes = plt.subplots(1, len(splits), figsize=(6 * len(splits), 0.45 * comp["model"].nunique() * 2 + 2),
                             sharex=True)
    for ax, split in zip(axes, splits):
        c = comp[comp["split"] == split].sort_values("mae", ascending=False)
        names = [label(m, f) for m, f in zip(c["model"], c["feature_set"])]
        ax.barh(names, c["mae"], color="#4C72B0")
        for y, v in enumerate(c["mae"]):
            ax.text(v, y, f" {v:.2f}", va="center", fontsize=8)
        ax.set_title(f"{split}: MAE (bps)")
        ax.set_xlabel("MAE (bps), lower is better")
    fig.tight_layout()
    fig.savefig(FIGURES / "mae_by_model.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(splits), figsize=(6 * len(splits), 4), sharey=True)
    for ax, split in zip(axes, splits):
        s = sub[sub["split"] == split]
        for (m, f), g in s.groupby(["model", "feature_set"]):
            ax.plot(g["period"], g["mae"], marker="o", label=label(m, f))
        ax.set_title(f"{split}: MAE by period")
        ax.set_ylabel("MAE (bps)")
    axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(FIGURES / "mae_by_period.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Evaluate prediction files (Part C).")
    ap.add_argument("--pred-dir", default=PRED_DIR)
    ap.add_argument("--n-boot", type=int, default=RULES["bootstrap"]["n_boot"],
                    help="override for quick runs; reported results use rules.json")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    preds = load_predictions(args.pred_dir)
    if (preds["split"] == RULES["final_split"]).any():
        raise SystemExit("final-split rows found: final scoring is a separate, one-time step")
    checks.run_all(preds)

    baseline, scores = select_baseline(preds)
    print(f"selected baseline on {RULES['selection_split']}: {baseline} "
          + ", ".join(f"{m}={v:.2f}" for m, v in sorted(scores.items(), key=lambda kv: kv[1])))

    bs = dict(RULES["bootstrap"], n_boot=args.n_boot)
    comp = comparison_table(preds, baseline)
    sub = subperiod_table(preds)
    paired = paired_table(preds, baseline, bs)

    TABLES.mkdir(parents=True, exist_ok=True)
    comp.to_csv(TABLES / "comparison.csv", index=False, float_format="%.4f")
    sub.to_csv(TABLES / "subperiods.csv", index=False, float_format="%.4f")
    paired.to_csv(TABLES / "paired_intervals.csv", index=False, float_format="%.4f")
    (TABLES / "selected_baseline.json").write_text(json.dumps(
        {"selection_split": RULES["selection_split"], "selected": baseline,
         "validation_mae": scores}, indent=2) + "\n")
    if not args.no_figures:
        figures(comp, sub)

    pd.set_option("display.width", 160)
    print("\n" + comp.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\n" + paired[["split", "a", "b", "diff", "ci_low", "ci_high", "rel_improvement"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote tables to {TABLES.relative_to(ROOT)}"
          + ("" if args.no_figures else f" and figures to {FIGURES.relative_to(ROOT)}"))


if __name__ == "__main__":
    main()
