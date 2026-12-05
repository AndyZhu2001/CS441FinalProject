"""Standalone inference script for frozen Part B models.

Loads saved model artifacts from training/artifacts/manifest.json and produces
long-format prediction CSVs compatible with evaluation/checks.py and
evaluation/evaluate.py. Designed for one-shot scoring on the unseen 2026 final
holdout data without retraining.

Usage, from the repository root:
  python -m training.predict
  python -m training.predict --features-dir data_2026 --splits final --out results/predictions/final_models.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from training.data import DATA_DIR, PRED_COLUMNS, ROOT
from training.models import BaseRangeModel

DEFAULT_MANIFEST = ROOT / "training" / "artifacts" / "manifest.json"
DEFAULT_OUT = ROOT / "results" / "predictions" / "models.csv"


def predict_from_manifest(features_dir=DATA_DIR, manifest_path=DEFAULT_MANIFEST,
                          splits=None, primary_only=False):
    features_dir = Path(features_dir)
    manifest_path = Path(manifest_path)
    artifacts_root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())

    entries = manifest["models"]
    if primary_only:
        entries = [e for e in entries if e.get("is_primary")]
        if not entries:
            raise ValueError("No primary model marked in manifest.json")

    allowed_splits = set(splits) if splits else None
    cache = {}
    frames = []

    for entry in entries:
        fs = str(entry["feature_set"])
        if fs not in cache:
            csv_path = features_dir / f"features_{fs}.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"Expected feature file not found: {csv_path}")
            df = pd.read_csv(csv_path)
            if allowed_splits is not None:
                df = df[df["split"].isin(allowed_splits)].copy()
            cache[fs] = df
        df = cache[fs]
        if df.empty:
            raise ValueError(f"No rows left in features_{fs}.csv after split filter {splits}")

        feature_names = entry["feature_names"]
        missing = [c for c in ["feature_date", "target_date", "split", "target_bps", *feature_names]
                   if c not in df.columns]
        if missing:
            raise ValueError(f"features_{fs}.csv missing columns: {missing}")
        if df[feature_names].isna().any().any():
            raise ValueError(f"features_{fs}.csv contains NaN feature values")

        model = BaseRangeModel.load(artifacts_root / entry["artifact_dir"])
        X = df[feature_names].to_numpy(dtype=np.float64)
        y_pred = np.asarray(model.predict(X), dtype=np.float64)
        if not np.isfinite(y_pred).all():
            raise ValueError(f"Non-finite predictions from {entry['model']} [{fs}]")
        if (y_pred < 0).any():
            raise ValueError(f"Negative predictions from {entry['model']} [{fs}]")

        out = df[["feature_date", "target_date", "split", "target_bps"]].copy()
        out = out.rename(columns={"target_bps": "y_true"})
        out["model"] = entry["model"]
        out["feature_set"] = fs
        out["y_pred"] = y_pred
        frames.append(out[PRED_COLUMNS])

    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description="Run inference with frozen Part B models.")
    ap.add_argument("--features-dir", default=DATA_DIR)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--splits", default=None,
                    help="Optional comma-separated split filter (e.g. 'final' or 'validation,development').")
    ap.add_argument("--primary-only", action="store_true",
                    help="Only run the frozen primary model.")
    args = ap.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()] if args.splits else None
    preds = predict_from_manifest(
        features_dir=args.features_dir,
        manifest_path=args.manifest,
        splits=splits,
        primary_only=args.primary_only,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out_path, index=False)
    print(f"wrote {len(preds)} rows to {out_path}")


if __name__ == "__main__":
    main()
