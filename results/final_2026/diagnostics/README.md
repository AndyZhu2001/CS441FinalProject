# Why significance changed: exploratory diagnostics

This analysis reads the saved development and final predictions. It does not
retrain models, select a new primary, change the official test, or replace
its decision. All original frozen inputs and official output hashes pass.
Run `python -m reporting.final_diagnostics` to reproduce these diagnostics.

## Direct statistical explanation

Define gain as MAE(baseline_mean5) minus MAE(MLP [14]); positive favors MLP.

| Quantity | Development (2022-2025) | Final (2026 Jan-Oct) |
| --- | ---: | ---: |
| Sessions | 1,002 | 209 |
| Mean gain (bps) | 5.3200 | 2.4025 |
| Relative MAE reduction | 12.46% | 7.30% |
| 95% interval for gain (bps) | [2.9318, 8.4618] | [-0.2553, 5.4667] |
| Bootstrap standard error (bps) | 1.4723 | 1.4668 |
| Standard deviation of daily gain (bps) | 31.2429 | 20.9801 |
| Fraction of days with smaller absolute error | 56.79% | 52.63% |

The mean gain more than halved while its estimated uncertainty stayed almost
the same. Smaller sample size limits precision, but the final interval did
not widen substantially: daily gain variability and temporal dependence also
changed. It is inaccurate to attribute the significance change solely to
sample size. The two periods are not a controlled sample-size experiment.

## Market conditions and conditional gains

Average realized next-session range fell from 124.79 to 95.32 bps; its standard
deviation fell from 83.16 to 47.80 bps. Both model and baseline had smaller
absolute errors in 2026; the baseline improved more in relative terms.

Regimes use **the available five-session mean range on feature_date**, not
future realized volatility. Thresholds are the original training-period
terciles: 79.9861 and 123.4535 bps. This analysis and grouping were chosen
post hoc, so all conditional results are exploratory point estimates.

| Regime | Development share | Final share | Development gain | Final gain |
| --- | ---: | ---: | ---: | ---: |
| Low | 24.95% | 43.06% | 1.5168 bps | -0.2290 bps |
| Medium | 36.13% | 35.41% | 3.3104 bps | 1.1172 bps |
| High | 38.92% | 21.53% | 9.6234 bps | 9.7794 bps |

The high-regime mean gain persisted, but such sessions became less common.
Low- and medium-regime gains also weakened. A symmetric arithmetic
composition decomposition attributes 1.5865 bps of the 2.9175 bps decline to
changed regime weights and 1.3310 bps to changed within-regime gains. This is
an accounting identity conditional on these bins, **not causal attribution**.
The high-regime final estimate uses only 45 sessions.

## Feature-set accounting

| Increment in MLP comparison | Development gain | Final gain |
| --- | ---: | ---: |
| Historical baseline to MLP [7] | 2.3523 bps | 1.0709 bps |
| MLP [7] to MLP [13] | 2.1494 bps | 1.2794 bps |
| MLP [13] to MLP [14] (VIX) | 0.8183 bps | 0.0522 bps |
| Total | 5.3200 bps | 2.4025 bps |

Each feature-set model was tuned independently on validation, so the increments
compare modeling pipelines; they are not pure causal feature effects. All
final 7-to-13 and 13-to-14 intervals cross zero. The VIX gain does not receive
independent confirmation in this window.

## Limits on the explanation

- Development was already inspected during the pilot. The training code does
  not select on development, but the broader research process may have been
  informed by it. The magnitude of any resulting optimism is not identified.
- Final was a new chronological holdout. A larger dataset does not by itself
  make development a stronger test of generalization.
- A significant development result and nonsignificant final result do not
  establish a significant difference between periods. Independently resampling
  20-day blocks within each period gives an exploratory interval of
  [-6.8199, +1.0177] bps for final-minus-development gain. This interval assumes
  independent periods, does not adjust for multiple comparisons and crosses zero.
- No evidence here identifies a particular economic event or causal mechanism.
- Compatibility warnings are documented in the main final report. Historical
  prediction reproduction differed by at most about 0.000212 bps, far below
  the observed 2.9175 bps change in mean gain.

## Defensible project conclusions

1. The frozen primary achieved a 7.30% final-holdout MAE reduction, but did not
   meet the prespecified joint acceptance criterion.
2. All 12 learned-model configurations had lower final point-estimate MAE than
   baseline_mean5. None of their existing 95% intervals against that baseline
   lay wholly below zero. These are descriptive comparisons, not 12 independent
   replications: they share dates, targets and many features.
3. The primary had lower aggregate MAE in Q1, Q2, Q3 and October. This is
   directional consistency, not a claim of significance in each period.
4. Error reduction appears state-dependent in the exploratory grouping.
   This motivates a future prespecified regime study with new data.
5. VIX's incremental benefit and neural-network superiority are not established
   by the final holdout. Descriptive HAR comparisons do not replace the primary.
6. The project demonstrates a reproducible forecasting and independent
   evaluation pipeline. It does not demonstrate trading profitability or
   guarantee future performance.

![Exploratory diagnosis](diagnosis.png)
