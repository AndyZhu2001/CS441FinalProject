"""Placeholder baseline predictions so the evaluation pipeline can run before
Part B delivers its prediction files.

TODO: who owns the baselines and HAR is still open with Part B. Replace or
remove these once that is settled; the evaluation code only reads prediction
files and does not care who wrote them.

Writes results/predictions/placeholder_baselines.csv in the shared format:
feature_date, target_date, split, model, feature_set, y_true, y_pred
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BPS = 10_000.0

# model name -> feature column holding the log range used as the forecast
ROLLING = {
    "baseline_persistence": "range_1",
    "baseline_mean5": "range_mean_5",
    "baseline_mean20": "range_mean_20",
}


def build(features: pd.DataFrame) -> pd.DataFrame:
    keys = features[["feature_date", "target_date", "split", "target_bps"]]
    frames = []
    for model, col in ROLLING.items():
        f = keys.copy()
        f["model"] = model
        f["y_pred"] = features[col] * BPS
        frames.append(f)
    train_median = features.loc[features["split"] == "train", "target_bps"].median()
    f = keys.copy()
    f["model"] = "baseline_train_median"
    f["y_pred"] = train_median
    frames.append(f)

    out = pd.concat(frames, ignore_index=True)
    out["feature_set"] = "none"
    out = out.rename(columns={"target_bps": "y_true"})
    return out[["feature_date", "target_date", "split", "model", "feature_set",
                "y_true", "y_pred"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", default=ROOT / "data" / "features_7.csv")
    ap.add_argument("--out", default=ROOT / "results" / "predictions" / "placeholder_baselines.csv")
    args = ap.parse_args()

    features = pd.read_csv(args.features)
    preds = build(features)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out, index=False)
    print(f"wrote {len(preds)} rows to {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main()
