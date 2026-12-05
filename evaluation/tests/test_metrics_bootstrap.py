"""Run from the repository root: python -m unittest discover -s evaluation/tests -t ."""

import unittest

import numpy as np

from evaluation.bootstrap import block_indices, paired_mae_diff
from evaluation.metrics import bias, mae, rel_mae_improvement, rmse


class MetricsTest(unittest.TestCase):
    def test_known_values(self):
        y, p = [10, 20, 30], [12, 18, 33]
        self.assertAlmostEqual(mae(y, p), 7 / 3)
        self.assertAlmostEqual(rmse(y, p), np.sqrt((4 + 4 + 9) / 3))
        self.assertAlmostEqual(bias(y, p), 1.0)

    def test_rel_improvement(self):
        self.assertAlmostEqual(rel_mae_improvement(95.0, 100.0), 0.05)
        with self.assertRaises(ValueError):
            rel_mae_improvement(1.0, 0.0)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            mae([1, 2], [1])
        with self.assertRaises(ValueError):
            mae([1, np.nan], [1, 2])


class BootstrapTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.y = rng.gamma(4.0, 10.0, size=500)
        self.p = self.y + rng.normal(0, 8, size=500)

    def test_block_indices_are_contiguous_runs(self):
        idx = block_indices(103, 20, np.random.default_rng(1))
        self.assertEqual(len(idx), 103)
        for start in range(0, 100, 20):
            run = idx[start:start + 20]
            self.assertTrue(np.all(np.diff(run) == 1))
        self.assertTrue(idx.min() >= 0 and idx.max() < 103)

    def test_identical_forecasts_give_zero(self):
        r = paired_mae_diff(self.y, self.p, self.p, n_boot=200)
        self.assertEqual(r["diff"], 0.0)
        self.assertEqual(r["ci_low"], 0.0)
        self.assertEqual(r["ci_high"], 0.0)

    def test_constant_extra_error_is_recovered(self):
        # a's absolute error is exactly 1 bp larger on every day
        err = np.abs(self.p - self.y)
        sign = np.where(self.p >= self.y, 1.0, -1.0)
        worse = self.y + sign * (err + 1.0)
        r = paired_mae_diff(self.y, worse, self.p, n_boot=200)
        self.assertAlmostEqual(r["diff"], 1.0)
        self.assertAlmostEqual(r["ci_low"], 1.0)
        self.assertAlmostEqual(r["ci_high"], 1.0)

    def test_better_forecast_has_negative_interval(self):
        better = self.y + 0.5 * (self.p - self.y)
        r = paired_mae_diff(self.y, better, self.p, n_boot=500)
        self.assertLess(r["diff"], 0)
        self.assertLess(r["ci_high"], 0)
        self.assertLessEqual(r["ci_low"], r["diff"])

    def test_seed_reproducible(self):
        a = paired_mae_diff(self.y, self.p * 1.1, self.p, n_boot=300, seed=7)
        b = paired_mae_diff(self.y, self.p * 1.1, self.p, n_boot=300, seed=7)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
