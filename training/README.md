# Model training (Part B)

Part B trains, selects, saves, and exports predictions for four model families across the three feature sets (`7`, `13`, `14`) defined in `data/protocol.json`:

* `ridge` — Regularized linear regression (`StandardScaler` + `Ridge`)
* `svr_rbf` — RBF-kernel Support Vector Regression ($\epsilon$-insensitive L1 loss)
* `xgboost` — Regularized gradient-boosted decision trees (`XGBRegressor`)
* `mlp` — 5-seed ensemble of small regularized PyTorch MLPs (`SiLU`, `Dropout`, `AdamW`, early stopping)

Historical baselines and HAR references live in `evaluation/baselines.py` (from `origin/jerry/baselines-har`).

## Layout

| Path | Purpose |
| --- | --- |
| `training/data.py` | Protocol-checked CSV loader and leak-free `FeaturePreprocessor` (`raw` / `log_pos`) |
| `training/models.py` | Uniform `fit` / `predict` / `save` / `load` wrappers for all four model families |
| `training/train.py` | Hyperparameter selection on `validation` MAE, model saving, and prediction export |
| `training/predict.py` | Standalone inference CLI for scoring unseen data (including 2026 `final`) without retraining |
| `training/diagnostics.py` | Generates learning/loss curves, hyperparameter sensitivity, feature-ablation, and forecast diagnostic plots |
| `training/artifacts/` | 12 saved model bundles + `manifest.json` naming the frozen primary model (`mlp [14]`) |
| `training/tests/` | Unit tests for anti-leakage, nonnegativity, save/load round-trips, and inference |
| `training/REPORT.md` | Full English training methodology, results, and Part C handoff report |

## Commands (run from repository root)

```sh
# 1. Train, tune on validation, save all 12 models, and write results/predictions/models.csv
python -m training.train

# 2. Reproduce predictions directly from saved artifacts (used later for 2026 final holdout)
python -m training.predict

# Example: one-shot scoring on the unseen 2026 final split once delivered by Part A
python -m training.predict \
  --features-dir data_2026 \
  --splits final \
  --out results/predictions/final_models.csv

# 3. Generate Part B training curves and diagnostic plots
python -m training.diagnostics

# 4. Run Part C evaluation pipeline (checks, tables, block-bootstrap CIs, figures)
python -m evaluation.evaluate

# 4. Run all unit tests (Part B + Part C)
python -m unittest discover -s training/tests -t .
python -m unittest discover -s evaluation/tests -t .
```

## Frozen Primary Model

Selected strictly by lowest `validation` (2019–2021) MAE before any inspection of 2026 data:

* **Primary model**: `mlp [14]` (`training/artifacts/mlp_14/`)
* **Validation MAE**: `38.14 bps` (`-18.0%` vs `baseline_mean5`, 95% block-bootstrap CI `[-11.48, -5.55]`)
* **Development MAE** (untouched 2022–2025): `37.39 bps` (`-12.5%` vs `baseline_mean5`, 95% CI `[-8.46, -2.93]`)
