"""Unit tests for Part B training, anti-leakage guarantees, saving, and inference.

Run from the repository root:
  python -m unittest discover -s training/tests -t .
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from training.data import FeaturePreprocessor, PRED_COLUMNS
from training.models import MODEL_REGISTRY, BaseRangeModel
from training.predict import predict_from_manifest
from training.train import tune_and_select


def make_synthetic_data(n_train=180, n_val=60, n_dev=60, seed=0):
    rng = np.random.default_rng(seed)
    n = n_train + n_val + n_dev
    df = pd.DataFrame({
        "range_1": rng.uniform(0.003, 0.04, n),
        "range_mean_5": rng.uniform(0.004, 0.035, n),
        "return_std_5": rng.uniform(0.002, 0.03, n),
        "range_mean_20": rng.uniform(0.004, 0.03, n),
        "return_std_20": rng.uniform(0.002, 0.025, n),
        "range_mean_60": rng.uniform(0.004, 0.025, n),
        "return_std_60": rng.uniform(0.002, 0.02, n),
        "rsi14": rng.uniform(20.0, 80.0, n),
        "macd_hist": rng.normal(0.0, 0.005, n),
        "vix_close": rng.uniform(10.0, 45.0, n),
    })
    noise = rng.lognormal(mean=0.0, sigma=0.15, size=n)
    df["target_bps"] = (
        1e4 * (0.3 * df["range_1"] + 0.45 * df["range_mean_5"] + 0.2 * df["range_mean_20"])
        + 1.5 * df["vix_close"]
        - 0.2 * (df["rsi14"] - 50.0)
    ).clip(lower=10.0) * noise

    dates = pd.bdate_range("2015-01-01", periods=n + 1).strftime("%Y-%m-%d")
    df["feature_date"] = dates[:-1]
    df["target_date"] = dates[1:]
    df["split"] = (
        ["train"] * n_train + ["validation"] * n_val + ["development"] * n_dev
    )
    feature_cols = [
        "range_1", "range_mean_5", "return_std_5", "range_mean_20",
        "return_std_20", "range_mean_60", "return_std_60", "rsi14",
        "macd_hist", "vix_close",
    ]
    return df, feature_cols


class PreprocessorTest(unittest.TestCase):
    def test_log_pos_only_logs_positive_features(self):
        df, cols = make_synthetic_data()
        tr = df[df["split"] == "train"]
        va = df[df["split"] == "validation"]
        pp = FeaturePreprocessor(cols, mode="log_pos").fit(tr[cols].to_numpy())
        self.assertIn(cols.index("range_1"), pp.log_indices)
        self.assertIn(cols.index("vix_close"), pp.log_indices)
        self.assertNotIn(cols.index("rsi14"), pp.log_indices)
        self.assertNotIn(cols.index("macd_hist"), pp.log_indices)

        Xt_tr = pp.transform(tr[cols].to_numpy())
        Xt_va = pp.transform(va[cols].to_numpy())
        self.assertTrue(np.isfinite(Xt_tr).all() and np.isfinite(Xt_va).all())
        np.testing.assert_allclose(Xt_tr.mean(axis=0), 0.0, atol=1e-12)


class ModelsTest(unittest.TestCase):
    def setUp(self):
        self.df, self.cols = make_synthetic_data()
        tr = self.df[self.df["split"] == "train"]
        va = self.df[self.df["split"] == "validation"]
        dv = self.df[self.df["split"] == "development"]
        self.X_tr, self.y_tr = tr[self.cols].to_numpy(), tr["target_bps"].to_numpy()
        self.X_va, self.y_va = va[self.cols].to_numpy(), va["target_bps"].to_numpy()
        self.X_dv, self.y_dv = dv[self.cols].to_numpy(), dv["target_bps"].to_numpy()

    def test_all_models_fit_predict_nonnegative_and_roundtrip_save_load(self):
        configs = {
            "ridge": {"feature_mode": "log_pos", "log_target": True, "alpha": 1.0},
            "svr_rbf": {"feature_mode": "log_pos", "log_target": True, "C": 1.0, "gamma": "scale", "epsilon": 0.05},
            "xgboost": {
                "target_mode": "log_l1", "max_depth": 2, "min_child_weight": 10,
                "n_estimators": 40, "learning_rate": 0.05, "early_stopping_rounds": 10, "seed": 441,
            },
            "mlp": {
                "feature_mode": "log_pos", "target_mode": "log_l1", "hidden_dims": [16],
                "dropout": 0.1, "weight_decay": 1e-2, "lr": 5e-3, "batch_size": 64,
                "max_epochs": 20, "patience": 5, "residual_linear": True, "seeds": [441, 442],
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, params in configs.items():
                model = MODEL_REGISTRY[name](self.cols, params)
                model.fit(self.X_tr, self.y_tr, X_val=self.X_va, y_val=self.y_va)
                pred_before = model.predict(self.X_dv)
                self.assertEqual(pred_before.shape, (len(self.X_dv),))
                self.assertTrue(np.isfinite(pred_before).all())
                self.assertTrue((pred_before >= 0).all())

                save_dir = Path(tmp) / name
                model.save(save_dir)
                loaded = BaseRangeModel.load(save_dir)
                pred_after = loaded.predict(self.X_dv)
                np.testing.assert_allclose(pred_before, pred_after, atol=1e-6, rtol=1e-6)

    def test_no_leakage_from_validation_labels_for_ridge_and_svr(self):
        for name, params in [
            ("ridge", {"feature_mode": "log_pos", "log_target": True, "alpha": 10.0}),
            ("svr_rbf", {"feature_mode": "log_pos", "log_target": True, "C": 1.0, "gamma": "scale", "epsilon": 0.05}),
        ]:
            m1 = MODEL_REGISTRY[name](self.cols, params).fit(self.X_tr, self.y_tr, self.X_va, self.y_va)
            m2 = MODEL_REGISTRY[name](self.cols, params).fit(self.X_tr, self.y_tr, self.X_va, np.full_like(self.y_va, 1e6))
            np.testing.assert_allclose(m1.predict(self.X_va), m2.predict(self.X_va), atol=1e-12)

    def test_predict_from_manifest_supports_unseen_final_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            artifacts = tmp_path / "artifacts"
            data_dir = tmp_path / "data"
            data_dir.mkdir()

            m = MODEL_REGISTRY["ridge"](self.cols, {"feature_mode": "log_pos", "log_target": True, "alpha": 1.0})
            m.fit(self.X_tr, self.y_tr)
            m.save(artifacts / "ridge_7")

            manifest = {
                "selection_split": "validation",
                "selection_metric": "mae",
                "models": [{
                    "model": "ridge",
                    "feature_set": "7",
                    "artifact_dir": "ridge_7",
                    "feature_names": self.cols,
                    "is_primary": True,
                }],
            }
            (artifacts / "manifest.json").write_text(json.dumps(manifest))

            final_df = self.df[self.df["split"] == "development"].copy()
            final_df["split"] = "final"
            final_df.to_csv(data_dir / "features_7.csv", index=False)

            preds = predict_from_manifest(
                features_dir=data_dir,
                manifest_path=artifacts / "manifest.json",
                splits=["final"],
                primary_only=True,
            )
            self.assertEqual(list(preds.columns), PRED_COLUMNS)
            self.assertEqual(len(preds), len(final_df))
            self.assertTrue((preds["split"] == "final").all())
            self.assertTrue((preds["y_pred"] >= 0).all())

    def test_tune_and_select_picks_lowest_val_mae(self):
        grid = [
            {"feature_mode": "raw", "log_target": False, "alpha": 1e6},
            {"feature_mode": "log_pos", "log_target": True, "alpha": 1.0},
        ]
        _, best_params, best_val, trials = tune_and_select(
            "ridge", self.cols, self.X_tr, self.y_tr, self.X_va, self.y_va, grid=grid
        )
        self.assertEqual(len(trials), 2)
        self.assertAlmostEqual(best_val["mae"], min(t["val_mae"] for t in trials))
        self.assertEqual(best_params["alpha"], 1.0)


if __name__ == "__main__":
    unittest.main()
