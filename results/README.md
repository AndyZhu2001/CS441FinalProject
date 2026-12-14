# Experiment Results

This directory stores model predictions, evaluation tables, figures, and the frozen 2026 holdout outcomes.

| Path | Description |
| :--- | :--- |
| [`final_2026/`](final_2026/) | Frozen 2026 holdout report ([`REPORT.md`](final_2026/REPORT.md)), [`summary.json`](final_2026/summary.json), comparison tables, quarterly breakdowns, and [`diagnostics/`](final_2026/diagnostics/) |
| [`tables/`](tables/) | Validation/development comparison tables, paired bootstrap intervals, HAR coefficients, tuning log (`876` configs), and training loss history |
| [`predictions/`](predictions/) | Out-of-sample forecast CSVs for all baselines/HAR references ([`baselines.csv`](predictions/baselines.csv)) and learned models ([`models.csv`](predictions/models.csv)) |
| [`figures/`](figures/) | Training curves, hyperparameter sensitivity, feature ablation, MAE by model/period, and residual diagnostics |
