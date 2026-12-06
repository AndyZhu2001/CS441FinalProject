# CS 441 Final Project

This project uses daily SPY data and VIX closing values to predict SPY's intraday price range for the next trading session. The target, `target_bps`, is the next session's log high-to-low range in basis points.

## Repository layout

| Path | Purpose |
| --- | --- |
| `part_b_handoff.zip` | Part A handoff notes, three feature CSVs, and the data protocol |
| [`data/`](data/) | Extracted development data |
| [`training/`](training/) | Part B training code and model configurations |
| [`evaluation/`](evaluation/) | Baseline comparisons, metrics, and final evaluation code |
| [`results/`](results/) | Predictions, metric tables, and figures |

## Getting started

Run this command from the repository root.

```sh
unzip -n part_b_handoff.zip -d data
```

1. Read `data/part_b_handoff.md`.
2. Select input columns using `data/protocol.json`.
3. Fit preprocessing and models on `train`.
4. Select models and hyperparameters on `validation`.
5. Use `development` for supplementary evaluation.

| Split | Samples |
| --- | ---: |
| `train` | 3,462 |
| `validation` | 756 |
| `development` | 1,002 |

The independent final test period runs from January 1 through October 30, 2026.

The frozen final-data preparation and one-time scoring procedure are in
[`evaluation/FINAL_README.md`](evaluation/FINAL_README.md). This uses the existing
MLP [14] primary and validation-selected baseline without retraining.

## Final holdout outcome

The 2026 holdout contains **209 sessions**, with no missing-input exclusions.
The unchanged MLP [14] achieved **30.4872 bps MAE**, versus **32.8897 bps** for
baseline_mean5: a **7.30%** reduction. The paired 95% interval for the MAE
difference is **[-5.4667, +0.2553] bps**. Because it includes zero, the
prespecified joint success criterion was **not met**.

See the [final results report](results/final_2026/REPORT.md),
[machine-readable decision](results/final_2026/summary.json), and
[data provenance](data/final_2026/manifest.json). No final ranking was used to
replace the primary model. The 2022-2025 results remain development evidence.
