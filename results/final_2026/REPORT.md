# Independent 2026 Final Holdout Results

**Outcome: the frozen MLP [14] reduced MAE by 7.30%, but the prespecified
success criterion was not met because the 95% confidence interval included
zero.** The primary model, weights, hyperparameters and inference procedure
were not changed after the final outcomes were collected.

## Data and analysis provenance

- Target window: January 1 through October 30, 2026, inclusive.
- Eligible target sessions: **209**, January 2 through October 30.
- Missing SPY sessions: **0**. Missing-input exclusions: **0**.
- The first prediction uses December 31, 2025 inputs.
- SPY quote OHLCV was downloaded from Yahoo Finance. VIX observations were
  downloaded from Cboe. Original HTTP payloads, URLs, retrieval times and
  SHA-256 values are in `../../data/final_2026/raw/`.
- The original 2005-2025 snapshots initialize rolling and EWM features.
  Recomputed historical features matched all 5,220 rows of the three Part A
  feature tables. Original snapshot hashes also matched Part A.
- Preparation/scoring code and 12 model bundles were frozen before collecting
  final outcomes. See `../../evaluation/final_freeze.json`.
- Final data hashes and exclusions are in `../../data/final_2026/manifest.json`.
- The single formal comparison is MLP [14] against baseline_mean5. Other
  comparisons are descriptive and have no multiplicity adjustment.
- The existing 2022-2025 development results were inspected during the pilot;
  they are not independent final-test evidence.

## Primary result

| Metric | baseline_mean5 | Frozen MLP [14] |
| --- | ---: | ---: |
| Sessions | 209 | 209 |
| MAE (bps) | 32.8897 | 30.4872 |
| RMSE (bps) | 46.2731 | 42.8132 |
| Bias (prediction minus truth, bps) | -0.5421 | -2.7933 |

- MAE difference, model minus baseline: **-2.4025 bps**.
- Relative MAE reduction: **7.3048%**.
- Paired 95% moving-block bootstrap interval: **[-5.4667, +0.2553] bps**.
- Frozen bootstrap settings: 20-session blocks, 2,000 replicates, seed 441,
  percentile interval.
- At least 5% relative improvement: **yes**.
- Confidence-interval upper bound below zero: **no**.
- Combined prespecified success decision: **not met**.

The point estimate favors MLP [14], but this experiment does not establish
statistical superiority over the prespecified historical baseline at the
chosen confidence level. This is not proof that the models are equivalent
or that the improvement is zero. It is also not evidence of trading profit.
The final sample is shorter than the development sample, and the observed
improvement is smaller. These facts do not justify changing the interval
method, significance threshold, target window, or primary model.

## Descriptive comparisons and feature increments

| Comparison | MAE difference (bps) | 95% interval (bps) |
| --- | ---: | ---: |
| MLP [14] minus HAR | -2.4666 | [-5.0399, -0.4396] |
| MLP [14] minus HAR-log | -1.1170 | [-3.2963, +0.6829] |
| MLP [14] minus HAR-VIX | -3.9050 | [-5.5076, -2.2159] |
| MLP [14] minus MLP [13] | -0.0522 | [-1.2972, +1.0352] |
| SVR [14] minus SVR [13] | -0.2809 | [-1.8178, +0.6669] |
| Ridge [14] minus Ridge [13] | +1.8191 | [-0.5736, +4.3431] |
| XGBoost [14] minus XGBoost [13] | +0.8050 | [-1.1190, +2.3656] |

MLP [14] has lower error than HAR and HAR-VIX with descriptive intervals
below zero. Its interval against HAR-log crosses zero. These comparisons
do not replace the frozen primary comparison.

All four VIX-increment intervals cross zero. Thus the development finding of
consistent VIX gains did not receive statistically significant confirmation
on this final window. All four 7-to-13 feature increments also have intervals
crossing zero. The lowest final point estimate is XGBoost [13] at 30.3157 bps;
this descriptive ranking does not change the primary or the success decision.

## Chronological performance

| Period | Sessions | Baseline MAE | Primary MAE | Relative reduction |
| --- | ---: | ---: | ---: | ---: |
| 2026 Q1 | 61 | 37.3508 | 34.3437 | 8.05% |
| 2026 Q2 | 62 | 40.1176 | 35.4475 | 11.64% |
| 2026 Q3 | 64 | 23.1179 | 22.8783 | 1.04% |
| October only (partial Q4) | 22 | 28.5780 | 27.9500 | 2.20% |

The primary has lower aggregate MAE in each reported period. The size of the
improvement varies substantially. These quarterly summaries are descriptive;
no quarterly significance claim is made.

![Frozen final evaluation overview](overview.png)

## Verification and reproducibility limits

- 27 automated tests passed before collection, including missing-session,
  future-feature leakage, missing-VIX, changed-weight, primary-selection,
  acceptance-condition and all-model synthetic inference checks.
- All 63 frozen file hashes passed after scoring. Existing model artifacts,
  development predictions, development tables and original rules are unchanged.
- Predictions cover 2,508 learned-model rows and 1,672 reference-model rows,
  all on the same 209 target dates.
- The official invocation receipt is `attempt.json`. `summary.json` records
  package versions, input hashes, output hashes and the acceptance decision.
- Existing serialized models were loaded in a newer library environment.
  scikit-learn and XGBoost emitted compatibility warnings. Before final
  scoring, historical inference reproduced the uploaded 62,640 predictions
  with maximum absolute difference approximately 0.000212 bps. The discrepancy
  is numerically immaterial to the reported result but is retained as a
  reproducibility limitation. No claim of bit-identical training is made.
- The outcome does not trigger retraining, retrospective model selection,
  alternative block-length searching, or a new final-test definition.

To reproduce the figure from the existing scored tables without scoring
again, run `python -m reporting.final_summary`.
