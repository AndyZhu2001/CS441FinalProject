# Supplementary Retraining Robustness Check

This directory contains the self-contained supplementary chronological-split experiment (`Training` 2005–2023, `Validation` 2024–2025, `Test` Jan 2 – Oct 30, 2026), included alongside the frozen primary experiment (which trained on 2005–2018 and validated on 2019–2021) without overwriting any original frozen artifact, prediction, or decision.

## Purpose & Key Outcome

- **Motivation:** Check whether the 2018 training cutoff in the frozen primary pipeline caused `MLP [14]` to miss the prespecified 95% confidence interval criterion on the 2026 holdout.
- **Chronological Split:** `train` = 2005–2023 (4,720 sessions), `validation` = 2024–2025 (502 sessions), `test` = Jan 2 – Oct 30, 2026 (209 sessions). All 876 candidate hyperparameter configurations across `Ridge`, `RBF SVR`, `XGBoost`, and `MLP` were rerun using `training/search.py` (with `models.py`, `data.py`, `baselines.py`, `bootstrap.py`, and `metrics.py` unchanged from the main pipeline).
- **Result:** Validation again selected `MLP [14]`, achieving **30.5628 bps** test MAE versus **32.8897 bps** for `baseline_mean5` (**7.08%** reduction, 95% paired moving-block bootstrap interval **[-0.6592, +5.6406] bps** for gain). Because the 2026 test set had already been inspected prior to retraining and the interval still includes zero, this confirms the 2018 cutoff was not the main bottleneck and leaves the frozen primary conclusion unchanged.

## Deliverables & Key Files

| Path | Contents |
| :--- | :--- |
| [`REPORT.md`](REPORT.md) | Full writeup of the supplementary chronological-split experiment |
| [`reproduce.py`](reproduce.py) | Standalone verification and full 876-candidate retuning script |
| [`training/search.py`](training/search.py) | Complete hyperparameter grid search and validation-MAE selection |
| [`results/summary.json`](results/summary.json) | Primary comparison summary (`MLP [14]` vs. `baseline_mean5`) |
| [`results/test_metrics.csv`](results/test_metrics.csv) | 2026 test metrics across all 20 models and references |
| [`models/`](models/) | All 12 saved retrained model artifacts (`mlp`, `ridge`, `svr_rbf`, `xgboost` × `7`, `13`, `14`) |
| [`data/`](data/) | 3-way split feature CSVs (`features_7.csv`, `features_13.csv`, `features_14.csv`) and `protocol.json` |
| [`config/`](config/) | Search grid, selected hyperparameters, baseline coefficients, and evaluation rules |
| [`provenance/`](provenance/) | Audit trail, freeze manifest, and verification receipts |

## Reproduction Commands

Verify all file SHA-256 hashes (Python standard library only):

```sh
python supplementary_retraining/reproduce.py --files-only
```

Verify file hashes, reload all 12 saved models and 8 baselines, and recompute every metric and the 95% paired bootstrap interval:

```sh
python supplementary_retraining/reproduce.py
```

Rerun the entire 876-candidate hyperparameter search into a separate output directory (without overwriting `models/` or `results/`):

```sh
python supplementary_retraining/reproduce.py --retune --output my_rerun
```
