# CS 441 Final Project — Forecasting SPY's Next-Day Trading Range with Machine Learning

| Group Member Names | NetIDs |
| :--- | :--- |
| Jianrui (Jerry) Zhang | `jerry12` |
| Mingru Zhu | `mingruz2` |
| Jiaming Xu | `jx53` |

## Deliverables & Reports

| Deliverable | Path |
| :--- | :--- |
| Final Project Report (Course Template) | [`docs/Final Project Report.docx`](docs/Final%20Project%20Report.docx) |
| Final Report (PDF & Markdown) | [`docs/report.pdf`](docs/report.pdf) · [`docs/report.md`](docs/report.md) |
| Presentation Slides | [`docs/CS441_Final_Slides_slide15_2026.pptx`](docs/CS441_Final_Slides_slide15_2026.pptx) |
| Presentation Video | [Illinois Media Space](https://mediaspace.illinois.edu/media/t/1_f9ra4xn7) · [`final presentation video.mp4`](final%20presentation%20video.mp4) |
| Project Proposal | [`docs/CS 441 Final Project Proposal.md`](docs/CS%20441%20Final%20Project%20Proposal.md) |
| Model Training & Selection Report | [`training/REPORT.md`](training/REPORT.md) |
| 2026 Holdout Evaluation & Diagnostics | [`results/final_2026/REPORT.md`](results/final_2026/REPORT.md) · [`results/final_2026/summary.json`](results/final_2026/summary.json) · [`results/final_2026/diagnostics/README.md`](results/final_2026/diagnostics/README.md) |
| Supplementary Retraining Robustness Check | [`supplementary_retraining/REPORT.md`](supplementary_retraining/REPORT.md) · [`supplementary_retraining/reproduce.py`](supplementary_retraining/reproduce.py) |

## Problem & Key Findings

- **Task:** Supervised daily time-series regression predicting SPY's next-session log high-to-low range in basis points, `target_bps = 10000 * ln(High[t+1] / Low[t+1])`, from end-of-day SPY OHLCV and Cboe VIX data.
- **Experimental Design:** Three nested feature sets (`7` volatility-history, `13` + technical indicators, `14` + VIX close) evaluated across 4 model families (`Ridge`, `RBF SVR`, `XGBoost`, `MLP`; 876 total configurations) and compared against 8 baseline/econometric references (`baseline_mean5`, `baseline_mean20`, `baseline_persistence`, `baseline_train_median`, `baseline_vix_implied`, `har`, `har_log`, `har_vix`).
- **Frozen Evaluation Protocol:** Preprocessing and model weights were fit on Training only; hyperparameters, early stopping, and the primary model (`MLP [14]`) and baseline (`baseline_mean5`) were frozen and SHA-256 hashed in [`evaluation/final_freeze.json`](evaluation/final_freeze.json) before collecting or scoring the 2026 holdout set once.
- **Results:** `MLP [14]` achieved **38.14 bps** validation MAE (vs. 46.52 bps for `baseline_mean5`) and **37.39 bps** development MAE (vs. 42.71 bps). On the 209-session 2026 holdout test, `MLP [14]` achieved **30.49 bps** MAE versus **32.89 bps** for `baseline_mean5` (**7.30%** reduction), with a paired 95% moving-block bootstrap interval of **[-5.47, +0.26] bps**. Because the interval includes zero, the prespecified joint success criterion was **not met**.

## Repository Layout

| Directory / File | Contents |
| :--- | :--- |
| [`docs/`](docs/) | Final report (`.docx`, `.pdf`, `.md`), figures, presentation slides, and proposal |
| [`data/`](data/) | Feature CSVs (`7`, `13`, `14`), protocol, historical raw data, 2026 holdout raw/processed data, and feature-generation scripts |
| [`training/`](training/) | Training pipeline, model wrappers, saved artifacts for all 12 selected models, diagnostics, and tests |
| [`evaluation/`](evaluation/) | Baseline/HAR implementations, paired moving-block bootstrap, frozen 2026 evaluation pipeline, and tests |
| [`results/`](results/) | Predictions, comparison tables, tuning logs, figures, and 2026 holdout & diagnostic reports |
| [`supplementary_retraining/`](supplementary_retraining/) | Self-contained 2005–2023 / 2024–2025 / 2026 chronological-split retraining check (`reproduce.py`, `training/search.py`, 12 models, data, and metrics) |
| [`part_b_handoff.zip`](part_b_handoff.zip) | Frozen Part A data archive (preserved for `evaluation/final_freeze.json` SHA-256 verification) |
| [`requirements.txt`](requirements.txt) | Python package dependencies |

## Data Splits

| Split | Target Dates | Samples | Purpose |
| :--- | :--- | ---: | :--- |
| Training | Apr 1, 2005 – Dec 31, 2018 | 3,462 | Fitting scalers and model weights |
| Validation | Jan 3, 2019 – Dec 31, 2021 | 756 | Hyperparameter search, early stopping, primary model & baseline selection |
| Development | Jan 4, 2022 – Dec 31, 2025 | 1,002 | Historical out-of-sample check (not used for selection) |
| 2026 Holdout Test | Jan 2, 2026 – Oct 30, 2026 | 209 | Frozen one-time final evaluation |

## Reproducing & Running Tests

Install dependencies:

```sh
pip install -r requirements.txt
```

Run unit tests from the repository root:

```sh
python -m unittest discover -s evaluation/tests -t .
python -m unittest discover -s training/tests -t .
```

For full pipeline details, see [`training/README.md`](training/README.md), [`evaluation/README.md`](evaluation/README.md), and [`evaluation/FINAL_README.md`](evaluation/FINAL_README.md).
