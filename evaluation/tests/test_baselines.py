"""Run from the repository root: python -m unittest discover -s evaluation/tests -t ."""

import unittest

import numpy as np
import pandas as pd

from evaluation.baselines import HAR_COLUMNS, LinearHAR, build, lad_scale


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({c: rng.uniform(0.004, 0.03, n) for c in HAR_COLUMNS})
    d["vix_close"] = rng.uniform(10, 40, n)
    d["feature_date"] = pd.bdate_range("2010-01-01", periods=n).strftime("%Y-%m-%d")
    d["target_date"] = pd.Series(d["feature_date"]).shift(-1).fillna("2099-01-01")
    d["split"] = np.where(np.arange(n) < 400, "train", "validation")
    return d


class HARTest(unittest.TestCase):
    def test_recovers_linear_coefficients(self):
        d = synthetic()
        y = 5 + 0.3 * d["range_1"] * 1e4 + 0.4 * d["range_mean_5"] * 1e4 + 0.2 * d["range_mean_20"] * 1e4
        m = LinearHAR(HAR_COLUMNS).fit(d, y)
        self.assertAlmostEqual(m.intercept_, 5, places=6)
        np.testing.assert_allclose(m.coef_, [0.3, 0.4, 0.2], atol=1e-8)

    def test_log_model_recovers_power_law(self):
        d = synthetic()
        x = d[HAR_COLUMNS].to_numpy() * 1e4
        y = np.exp(0.5) * x[:, 0] ** 0.2 * x[:, 1] ** 0.5 * x[:, 2] ** 0.3
        m = LinearHAR(HAR_COLUMNS, log=True).fit(d, y)
        np.testing.assert_allclose(m.coef_, [0.2, 0.5, 0.3], atol=1e-8)
        np.testing.assert_allclose(m.predict(d), y, rtol=1e-8)

    def test_lad_scale(self):
        x = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        y = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
        self.assertEqual(lad_scale(x, y), 3.0)  # median, not pulled by the outlier

    def test_fits_on_train_only(self):
        d = synthetic()
        d["target_bps"] = 100.0
        val = d["split"] == "validation"
        preds, _ = build(d)
        d2 = d.copy()
        d2.loc[val, "target_bps"] = 1e6  # changing non-train labels must not move any forecast
        preds2, _ = build(d2)
        np.testing.assert_allclose(preds["y_pred"], preds2["y_pred"])


if __name__ == "__main__":
    unittest.main()
