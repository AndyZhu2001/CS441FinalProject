"""Paired moving-block bootstrap for the difference in MAE between two forecasts.

Both forecasts must be aligned on the same target dates, in chronological order.
Each replicate draws ceil(n / L) blocks of L consecutive days (start chosen
uniformly from 0..n-L), concatenates them and truncates to n. The same indices
are used for both forecasts, so the comparison stays paired and keeps the
short-range dependence of daily errors inside each block.
"""

import numpy as np


def block_indices(n, block_length, rng):
    if block_length < 1:
        raise ValueError("block_length must be >= 1")
    if n < block_length:
        raise ValueError(f"need at least block_length={block_length} samples, got {n}")
    n_blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n - block_length + 1, size=n_blocks)
    idx = (starts[:, None] + np.arange(block_length)[None, :]).ravel()
    return idx[:n]


def paired_mae_diff(y_true, pred_a, pred_b, block_length=20, n_boot=2000,
                    ci_level=0.95, seed=441):
    """MAE(a) - MAE(b) with a percentile block-bootstrap interval.

    Negative values mean forecast a has lower error than forecast b.
    """
    y_true = np.asarray(y_true, dtype=float)
    abs_a = np.abs(np.asarray(pred_a, dtype=float) - y_true)
    abs_b = np.abs(np.asarray(pred_b, dtype=float) - y_true)
    if not (abs_a.shape == abs_b.shape == y_true.shape):
        raise ValueError("inputs must have the same length")
    loss_diff = abs_a - abs_b
    n = loss_diff.size

    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        boot[i] = loss_diff[block_indices(n, block_length, rng)].mean()

    alpha = (1.0 - ci_level) / 2.0
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    mae_b = float(abs_b.mean())
    return {
        "n": int(n),
        "mae_a": float(abs_a.mean()),
        "mae_b": mae_b,
        "diff": float(loss_diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "rel_improvement": float(1.0 - abs_a.mean() / mae_b),
        "block_length": int(block_length),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
