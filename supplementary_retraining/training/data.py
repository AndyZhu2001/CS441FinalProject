"""Data loading and leak-free preprocessing utilities for Part B."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Strictly positive right-skewed volatility / ratio features that benefit from log transform.
POSITIVE_LOG_FEATURES = {
    "range_1",
    "range_mean_5",
    "return_std_5",
    "range_mean_20",
    "return_std_20",
    "range_mean_60",
    "return_std_60",
    "atr14",
    "bbwidth20",
    "volume_ratio",
    "vix_close",
}

PRED_COLUMNS = [
    "feature_date",
    "target_date",
    "split",
    "model",
    "feature_set",
    "y_true",
    "y_pred",
]


def load_protocol(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    return json.loads((data_dir / "protocol.json").read_text())


def load_feature_frame(feature_set, data_dir=DATA_DIR):
    """Load features_<feature_set>.csv and verify required protocol columns."""
    data_dir = Path(data_dir)
    protocol = load_protocol(data_dir)
    feature_set = str(feature_set)
    if feature_set not in protocol["feature_sets"]:
        raise ValueError(f"Unknown feature_set={feature_set!r}; expected one of {list(protocol['feature_sets'])}")

    cols = protocol["feature_sets"][feature_set]
    path = data_dir / f"features_{feature_set}.csv"
    df = pd.read_csv(path)
    missing = [c for c in ["feature_date", "target_date", "split", "target_bps", *cols] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if df[cols].isna().any().any():
        raise ValueError(f"{path} contains NaN values in feature columns")
    return df, cols


class FeaturePreprocessor:
    """Leak-free feature transformer fitted strictly on training data.

    Supports two modes:
      - 'raw': StandardScaler only
      - 'log_pos': log(clip(x, eps)) on strictly positive volatility features, then StandardScaler
    """

    def __init__(self, feature_names, mode="log_pos", eps=1e-8):
        if mode not in ("raw", "log_pos"):
            raise ValueError(f"Unsupported feature transform mode: {mode!r}")
        self.feature_names = list(feature_names)
        self.mode = mode
        self.eps = float(eps)
        self.log_indices = [
            i for i, name in enumerate(self.feature_names) if name in POSITIVE_LOG_FEATURES
        ]
        self.scaler = StandardScaler()
        self.fitted_ = False

    def _apply_log(self, X):
        X = np.asarray(X, dtype=np.float64).copy()
        if self.mode == "log_pos" and self.log_indices:
            X[:, self.log_indices] = np.log(np.clip(X[:, self.log_indices], self.eps, None))
        return X

    def fit(self, X):
        X_t = self._apply_log(X)
        self.scaler.fit(X_t)
        self.fitted_ = True
        return self

    def transform(self, X):
        if not self.fitted_:
            raise RuntimeError("FeaturePreprocessor must be fitted before transform()")
        X_t = self._apply_log(X)
        return self.scaler.transform(X_t)

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def extract(self, df):
        return df[self.feature_names].to_numpy(dtype=np.float64)
