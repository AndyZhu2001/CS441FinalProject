"""Historical baselines and HAR-style reference models.

Writes results/predictions/baselines.csv in the shared long format
(feature_date, target_date, split, model, feature_set, y_true, y_pred) and the
fitted HAR coefficients to results/tables/har_coefficients.csv.

Rolling baselines (no fitting; the candidates in rules.json):
  baseline_persistence   today's log range
  baseline_mean5         mean log range over the last 5 sessions
  baseline_mean20        mean log range over the last 20 sessions
Extra references (fitted on train only, never used to pick the baseline):
  baseline_train_median  median train target
  baseline_vix_implied   c * VIX / sqrt(252), scale c fitted on train by least absolute deviation
  har                    OLS of the next range on the daily, weekly (5) and monthly (20) ranges
  har_log                the same regression in logs; exp(fit) estimates the conditional median
  har_vix                har plus the same-session VIX close (HAR-X)

All features come from data/features_*.csv, so every forecast only uses
information available at the close of feature_date. Every model has
feature_set "none": these are fixed-spec references, not part of the 7/13/14
feature-group comparison.

Usage, from the repository root:
  python -m evaluation.baselines
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BPS = 10_000.0
FIT_SPLIT = "train"

ROLLING = {
    "baseline_persistence": "range_1",
    "baseline_mean5": "range_mean_5",
    "baseline_mean20": "range_mean_20",
}
HAR_COLUMNS = ["range_1", "range_mean_5", "range_mean_20"]  # daily, weekly, monthly


def ols(X, y):
    """Least squares with an intercept. Returns (intercept, coefficients)."""
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta[0], beta[1:]


def lad_scale(x, y):
    """c minimising sum |y - c x| for x > 0: the x-weighted median of y / x."""
    r = y / x
    order = np.argsort(r)
    cw = np.cumsum(x[order])
    return float(r[order][np.searchsorted(cw, 0.5 * cw[-1])])


class LinearHAR:
    """y = a + sum_k b_k x_k, fitted by OLS; optionally in logs."""

    def __init__(self, columns, log=False, scale=None):
        self.columns, self.log = list(columns), log
        # range columns are in log-range units; put them in bps like the target
        self.scale = scale or {c: (BPS if c.startswith("range") else 1.0) for c in self.columns}

    def _design(self, df):
        X = np.column_stack([df[c].to_numpy(float) * self.scale[c] for c in self.columns])
        return np.log(X) if self.log else X

    def fit(self, df, y):
        y = np.asarray(y, float)
        self.intercept_, self.coef_ = ols(self._design(df), np.log(y) if self.log else y)
        return self

    def predict(self, df):
        z = self.intercept_ + self._design(df) @ self.coef_
        return np.exp(z) if self.log else z

    def params(self):
        return {"intercept": self.intercept_, **dict(zip(self.columns, self.coef_))}


def build(features):
    """features: features_14.csv (a superset of the 7-column file)."""
    keys = features[["feature_date", "target_date", "split", "target_bps"]]
    train = features[features["split"] == FIT_SPLIT]
    y_train = train["target_bps"].to_numpy(float)
    preds, coefs = {}, []

    for model, col in ROLLING.items():
        preds[model] = features[col].to_numpy(float) * BPS

    preds["baseline_train_median"] = np.full(len(features), np.median(y_train))

    vix_daily = lambda df: df["vix_close"].to_numpy(float) / np.sqrt(252.0)  # % per day
    c = lad_scale(vix_daily(train), y_train)
    preds["baseline_vix_implied"] = c * vix_daily(features)
    coefs.append({"model": "baseline_vix_implied", "term": "scale", "value": c})

    hars = {
        "har": LinearHAR(HAR_COLUMNS),
        "har_log": LinearHAR(HAR_COLUMNS, log=True),
        "har_vix": LinearHAR(HAR_COLUMNS + ["vix_close"]),
    }
    for name, m in hars.items():
        m.fit(train, y_train)
        preds[name] = m.predict(features)
        coefs += [{"model": name, "term": k, "value": v} for k, v in m.params().items()]

    frames = []
    for model, p in preds.items():
        f = keys.copy()
        f["model"] = model
        f["y_pred"] = p
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out["feature_set"] = "none"
    out = out.rename(columns={"target_bps": "y_true"})
    cols = ["feature_date", "target_date", "split", "model", "feature_set", "y_true", "y_pred"]
    return out[cols], pd.DataFrame(coefs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", default=DATA / "features_14.csv")
    ap.add_argument("--out", default=ROOT / "results" / "predictions" / "baselines.csv")
    ap.add_argument("--coef-out", default=ROOT / "results" / "tables" / "har_coefficients.csv")
    args = ap.parse_args()

    features = pd.read_csv(args.features)
    preds, coefs = build(features)
    for path, df in ((Path(args.out), preds), (Path(args.coef_out), coefs)):
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"wrote {len(df)} rows to {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    print("\n" + coefs.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
