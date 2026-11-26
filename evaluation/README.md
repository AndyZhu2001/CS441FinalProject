# Model evaluation

Keep the historical baselines, HAR-style baseline, and evaluation code here. Use the same target dates when comparing the three feature sets. Report mean absolute error in basis points as the primary metric.

Run from the repository root:

```sh
python -m evaluation.baselines      # writes results/predictions/baselines.csv
python -m evaluation.evaluate       # reads every CSV in results/predictions/
python -m unittest discover -s evaluation/tests -t .
```

## Baselines and HAR (`baselines.py`)

| Model | Forecast of next-session range (bps) | Role |
| --- | --- | --- |
| `baseline_persistence` | today's range | baseline candidate |
| `baseline_mean5` | 5-session mean range | baseline candidate |
| `baseline_mean20` | 20-session mean range | baseline candidate |
| `baseline_train_median` | median train target | extra reference |
| `baseline_vix_implied` | c · VIX / √252, c fitted on train by least absolute deviation | extra reference |
| `har` | OLS on daily, 5-session and 20-session ranges | extra reference |
| `har_log` | the same regression in logs; exp(fit) estimates the conditional median | extra reference |
| `har_vix` | `har` plus the same-session VIX close (HAR-X) | extra reference |

The reference baseline for the success criterion is still picked among the three candidates by validation MAE (`rules.json`). The extra references are fitted on `train` only and are compared against that baseline, but never used to select it. Fitted coefficients are in `results/tables/har_coefficients.csv`.

Learned models from Part B go in `results/predictions/` as further CSVs in the same long format (`feature_date, target_date, split, model, feature_set, y_true, y_pred`) with `feature_set` set to `7`, `13` or `14`.
