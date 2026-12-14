# Supplementary chronological-split experiment

The validation-selected primary is **mlp [14]**. On the same 209 test sessions, its MAE is **30.5628 bps**, compared with **32.8897 bps** for baseline_mean5. The relative MAE reduction is **7.08%**.

The MAE reduction (baseline minus model) is **2.3270 bps**, with paired 95% moving-block interval **[-0.6592, 5.6406] bps**. The numerical criterion of at least 5% improvement plus an interval above zero is **not met**.

**Evidence status:** This experiment was requested after the original 2026 results were inspected. Its primary and hyperparameters were selected using only 2024–2025 validation MAE, then frozen before this experiment's test scoring. Reusing 2026 does not create a new untouched confirmatory test. The original conclusion remains preserved, regardless of the new interval.

## Data and chronology

| Role | Target period | Usable samples | Purpose |
|---|---|---:|---|
| Training | 2005–2023 | 4,720 | Fit preprocessing and model parameters |
| Validation | 2024–2025 | 502 | Select hyperparameters, stopping epochs and primary |
| Test | January 2–October 30, 2026 | 209 | Evaluate frozen new choices |

The original daily source begins January 3, 2005. Rolling windows use the first 60 sessions as context; the first usable target is April 1, 2005. All splits use **target dates**. The first validation target (January 2, 2024) uses December 29, 2023 observations. The first test target (January 2, 2026) uses December 31, 2025 observations. Such lagged context is available when forecasting.

Reconstruction restored two previously discarded boundary targets, January 2, 2019 and January 3, 2022. Both now belong to Training. No 2022–2025 gap remains. Features and target definitions are unchanged. The three feature sets share dates and labels. Test coverage remains January–October; this is not a full-year 2026 result.

## Training and selection

All original 876 candidate configurations were rerun: Ridge 96, RBF SVR 480, XGBoost 216 and MLP 84 across the three feature sets. Each MLP candidate averages five seeds (441–445). Scaling and model weights use Training only. Validation controls early stopping where supported. The selected models were **not refitted on Training plus Validation**.

Baseline candidates are persistence, 5-day mean and 20-day mean. Validation selected baseline_mean5. Its validation MAE is 39.5048 bps. The new primary's validation MAE is 31.6745 bps. Selection-period estimates are optimistic because they also choose the models.

Primary settings:

```json
{
  "feature_mode": "raw",
  "target_mode": "log_l1",
  "hidden_dims": [
    64,
    32
  ],
  "dropout": 0.15,
  "weight_decay": 0.01,
  "lr": 0.003,
  "batch_size": 256,
  "max_epochs": 250,
  "patience": 25,
  "residual_linear": true,
  "seeds": [
    441,
    442,
    443,
    444,
    445
  ]
}
```

## Complete comparison

All errors use log-range basis points. Positive bias means overprediction. HAR variants, train median and VIX-scaled forecasts are extra references, separate from the five main methods (one rolling baseline plus four learned families).

| Method | Features | Validation MAE | Test MAE | Test RMSE | Test bias |
|---|---:|---:|---:|---:|---:|
| baseline_mean20 | none | 44.7288 | 33.5750 | 46.1135 | -0.6855 |
| baseline_mean5 | none | 39.5048 | 32.8897 | 46.2731 | -0.5421 |
| baseline_persistence | none | 42.7155 | 41.0678 | 55.9880 | -0.3077 |
| baseline_train_median | none | 45.8669 | 36.2697 | 47.7084 | 1.5776 |
| baseline_vix_implied | none | 38.0831 | 33.5189 | 43.8226 | 10.0028 |
| har | none | 37.7912 | 33.1694 | 45.0258 | 1.9132 |
| har_log | none | 36.3365 | 31.7050 | 44.5628 | -6.2555 |
| har_vix | none | 35.9979 | 33.5246 | 44.5527 | 11.2416 |
| mlp | 13 | 32.7029 | 30.4895 | 43.2510 | -7.6291 |
| mlp **(primary)** | 14 | 31.6745 | 30.5628 | 42.7694 | -2.4315 |
| mlp | 7 | 35.2590 | 31.6754 | 45.1044 | -8.7862 |
| ridge | 13 | 33.1975 | 30.8350 | 43.4130 | -5.9766 |
| ridge | 14 | 32.0097 | 31.6720 | 43.6121 | -0.2490 |
| ridge | 7 | 36.3350 | 31.6709 | 44.5456 | -6.5203 |
| svr_rbf | 13 | 33.1431 | 30.3581 | 43.7166 | -10.2183 |
| svr_rbf | 14 | 32.0130 | 30.7112 | 43.2175 | -4.6516 |
| svr_rbf | 7 | 35.0339 | 31.8124 | 45.2286 | -8.9673 |
| xgboost | 13 | 34.1101 | 30.2036 | 42.6559 | -4.2597 |
| xgboost | 14 | 32.0327 | 30.1703 | 42.0561 | 0.5682 |
| xgboost | 7 | 36.0068 | 31.5666 | 44.6859 | -6.9313 |

## Uncertainty and interpretation

The bootstrap pairs forecasts by target date and resamples contiguous blocks of 20 sessions. It uses 2,000 draws, seed 441 and a percentile 95% interval. The positive-gain convention here reverses both signs and endpoint order from the saved model-minus-baseline CSV. Other model and feature comparisons are descriptive, without multiplicity adjustment.

There are 1 model/reference comparisons with an interval wholly below zero versus the selected baseline. **XGBoost [13]** has test MAE 30.2036 bps, an 8.17% reduction. Its gain interval is **[0.2924, 5.2247] bps**, wholly above zero. This is an exploratory finding without adjustment for the other comparisons. It does not replace the validation-selected primary or establish a new confirmatory success. XGBoost [14] has the lowest point MAE (30.1703 bps), but its own baseline interval includes zero.

All eight 7-to-13 and 13-to-14 feature gain intervals include zero. The MLP VIX increment is slightly negative on this test: 14-feature MAE is 30.5628 versus 30.4895 for 13 features. These comparisons do not establish a reliable incremental benefit of VIX or the six added indicators.

Consult `test_paired_intervals.csv` for all comparisons. A nonsignificant result does not prove equality or no predictive value. These forecasts do not establish trading profitability. A model-family winner on this one period does not establish general superiority.

## Reproduction

See the package README and run `python reproduce.py` from this extracted folder. All dataset labels are train, validation and test. The source experiment receipts are in `provenance/`; `MANIFEST.json` verifies the packaged copies.
