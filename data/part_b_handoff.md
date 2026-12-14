# SPY Next-Day Trading Range Dataset Guide

All three CSV files share the exact same samples and labels. The 13-feature file adds 6 SPY technical indicators, and the 14-feature file adds 1 Cboe VIX feature.

| Data file | Feature set | Comparison purpose |
| --- | --- | --- |
| [features_7.csv](features_7.csv) | 7 SPY historical volatility features | Baseline feature set for comparison |
| [features_13.csv](features_13.csv) | First 7 features + 6 SPY technical indicators | Compared against 7-feature set to measure indicator gain |
| [features_14.csv](features_14.csv) | First 13 features + Cboe VIX close | Compared against 13-feature set to measure VIX gain |

The table below lists model inputs in CSV column order. Rolling windows are measured in trading days and include the prediction day.

| Column | First added | Definition |
| --- | --- | --- |
| `range_1` | 7-feature | Same-day log range, `ln(High / Low)`. |
| `range_mean_5` | 7-feature | Mean log range over the last 5 trading sessions. |
| `return_std_5` | 7-feature | Standard deviation of close-to-close log returns over the last 5 sessions. |
| `range_mean_20` | 7-feature | Mean log range over the last 20 trading sessions. |
| `return_std_20` | 7-feature | Standard deviation of close-to-close log returns over the last 20 sessions. |
| `range_mean_60` | 7-feature | Mean log range over the last 60 trading sessions. |
| `return_std_60` | 7-feature | Standard deviation of close-to-close log returns over the last 60 sessions. |
| `atr14` | 13-feature | 14-day smoothed Average True Range divided by closing price. |
| `bbwidth20` | 13-feature | 20-day Bollinger Band width: `4 * std(close, 20) / mean(close, 20)`. |
| `rsi14` | 13-feature | 14-day Relative Strength Index computed with smoothed gains and losses. |
| `macd_hist` | 13-feature | MACD histogram divided by closing price (parameters 12, 26, 9). |
| `volume_ratio` | 13-feature | 5-day average volume divided by 20-day average volume. |
| `volume_zscore` | 13-feature | Z-score of today's volume relative to its 20-day mean. |
| `vix_close` | 14-feature | Cboe VIX closing value on the prediction day (predicted after both SPY and VIX close). |

Each row also includes `feature_date`, `target_date`, `split`, and `target_bps`. The first two columns record the prediction date and the next trading session date. `split` identifies the dataset split, and `target_bps` is the label equal to the next session's log range multiplied by `10,000`.

1. Filter rows by `split`.
2. Select input columns using `feature_sets` in [protocol.json](protocol.json).
3. Fit preprocessing and models on `train`.
4. Select models and hyperparameters on `validation`.
5. Use `development` for supplementary out-of-sample evaluation.

| Split | Years | Samples |
| --- | --- | ---: |
| `train` | 2005–2018 | 3,462 |
| `validation` | 2019–2021 | 756 |
| `development` | 2022–2025 | 1,002 |

January 1 through October 30, 2026 is held out as the independent final test period. All three historical CSVs end in 2025.
