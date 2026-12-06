# Frozen 2026 final evaluation

The primary remains the uploaded **MLP [14]**, with its original five seeds,
weights, transforms and hyperparameters. The reference remains
**baseline_mean5**, selected on validation. No model is retrained or selected
using 2026 outcomes. The 2022-2025 development period was inspected during the
pilot and is not an independent holdout.

## Protocol

- Target sessions: 2026-01-01 through 2026-10-30, inclusive.
- Calendar: 209 scheduled NYSE cash-equity sessions, January 2 through October
  30. January 2 uses December 31, 2025 features. The published NYSE holiday
  source is recorded in the preparation code and the resulting manifest.
- Label: `10000 * log(next-session high / low)`, in basis points.
- Inputs: the unchanged Part A 7/13/14 feature sets. Forecast time is after
  both same-session SPY and VIX observations have been published.
- SPY: original Yahoo quote OHLCV convention, not adjusted close. Preserve
  historical snapshots and append original 2026 quotes. Verify overlapping
  December 31 records. Fail on missing SPY sessions or invalid OHLCV rather
  than silently treating a later observation as the next trading session.
- Missing same-session VIX: exclude that prediction date from all feature
  sets. Record exclusions. Never forward-fill or use a future VIX observation.
- Historical references: use existing saved HAR/VIX coefficients and the
  original training median. Do not fit a reference on final data.
- Primary acceptance: relative MAE reduction **at least 5%** and upper bound
  of the paired 95% MAE-difference interval **below zero**.
- Uncertainty: the original 20-session moving-block bootstrap, 2,000
  replicates, seed 441, percentile interval. Other model, feature, HAR and
  quarterly results are descriptive, with no multiple-comparison correction.
- Model rankings on final do not change the primary. A failed acceptance
  criterion is reported as a failure, without subsequent tuning.

## Commands

Install the repository requirements, then run from the repository root:

```sh
unzip -n part_b_handoff.zip -d data
python -m unittest discover -v
python -m evaluation.final --freeze
python -m data.prepare_final --download
python -m evaluation.final
```

The freeze captures hashes of model artifacts, historical inputs, original
rules and scoring/preparation code **before** collection. An existing freeze
cannot be overwritten. Downloads preserve their first successful HTTP body.
After successful preparation, the data manifest and feature files cannot be
silently replaced. All hashes are rechecked before scoring. The scorer also
reconstructs final features from raw inputs and compares the saved tables.

`results/final_2026/attempt.json` records the official scoring invocation.
The scorer refuses a second invocation. If an operational failure occurs,
preserve the attempt and logs for an explicit audit; do not delete receipts
and rerun silently. Tests use synthetic outcomes and historical development
data, never final outcomes.

## Outputs

- `data/final_2026/raw/`: original HTTP payloads and retrieval receipts.
- `data/final_2026/`: three feature tables, final SPY quotes and a provenance
  manifest containing coverage and exclusions.
- `evaluation/final_freeze.json`: pre-outcome model and analysis freeze.
- `results/final_2026/`: all frozen predictions, comparison metrics, paired
  intervals, quarterly metrics and the primary acceptance decision.
- `results/final_2026/summary.json`: exact runtime package versions, input and
  output hashes, sample counts and official pass/fail conditions.

The final directory is separate from `results/predictions/`; the development
evaluator intentionally continues to reject final rows. Existing results
remain unchanged.

Artifact loading can warn about library-version differences. Historical
round-trip predictions should be verified before the final run. Record the
actual scoring environment instead of claiming that unpinned requirements
guarantee bit-identical training reproduction.
