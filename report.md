# CS 441 - Final Project

**Project title:** Forecasting SPY's Next-Day Trading Range with Machine Learning

| Group Member Names | NetIDs |
|:---|:---|
| Jianrui (Jerry) Zhang | jerry12 |
| Mingru Zhu | mingruz2 |
| Jiaming Xu | jx53 |

## 1. Problem Description

### Motivation

*What is the purpose of your machine learning model or application? What problem does it address?*

After the market closes, people who hold SPY (the S&P 500 ETF) often want to know whether tomorrow will be a quiet day or a wild one. Our model takes the market data available at today's close and predicts one number: how wide SPY's high-to-low range will be in the next trading session. We also wanted to test something we were curious about: do the indicators traders love (RSI, MACD, Bollinger bands, volume) and the VIX tell you anything about tomorrow's range that recent volatility doesn't already tell you?

### Use case

*Who is the intended user? When would it be used? What is the benefit?*

The user is an individual investor planning the next day after the 4 PM ET close. They would see something like "expected range for Monday: about 150 bps, versus 139 bps from the 5-day average," which could affect how tight they set a stop or how large a position they hold. What we built is a proof of concept (the data, training and scoring pipeline), not a finished app. It doesn't predict direction or exact prices, and we never tested whether it makes money.

### Formalize the machine learning problem

*What are the raw inputs, and what are you trying to predict?*

This is supervised regression on a daily time series. The raw inputs are SPY's daily open, high, low, close and volume plus the VIX close, all published by the close of day *t*, which we turn into 7, 13 or 14 numerical features. The output is one nonnegative number, the next session's log range in basis points: `target_bps = 10000 × ln(High[t+1] / Low[t+1])`. A value of 100 bps means the high was about 1% above the low.

Two real test rows, with range values in bps. Throughout the report, the number in brackets is the feature count, so MLP [14] is the MLP with 14 features.

| | Quiet day | Volatile day |
|---|---:|---:|
| Feature date → target date | Sep 2 → Sep 3, 2026 | Mar 6 → Mar 9, 2026 |
| Today's range | 61.5 | 94.4 |
| 5-day mean range | 66.1 | 139.2 |
| RSI14 | 51.9 | 38.4 |
| VIX close | 15.20 | 29.49 |
| **baseline_mean5 forecast** | 66.1 | 139.2 |
| **MLP [14] forecast** | 81.2 | 149.8 |
| **Actual next-day range** | 85.4 | 261.2 |

In the quiet example the model landed about 4 bps from the truth. In the volatile one both forecasts fell well short, but the model leaned the right way.

## 2. ML Approach

### Approach design

*For each baseline and proposed approach: what is the model and features; why it was chosen; how it is trained; what hyperparameters need to be tested.*

**Feature sets.** Every learned model was trained on three nested feature sets, so going from 7 to 13 to 14 shows directly what each group adds.

| Set | Features | Idea |
|---|---|---|
| **7** (history) | today's log range; mean log range over 5/20/60 days; std. dev. of daily log returns over 5/20/60 days | How volatile has SPY been recently, at three time scales? |
| **13** (+ technical) | the 7 above + ATR14 / price, Bollinger band width (20), RSI14, MACD histogram / price, 5-day / 20-day volume ratio, volume z-score | The indicators traders actually look at |
| **14** (+ VIX) | the 13 above + VIX close | The options market's own forward-looking volatility estimate |

**Baseline: 5-day mean range.** This predicts that tomorrow's range equals the average of the last five, with nothing to fit. Volatility is very persistent, so this is already a decent forecast and a fair thing to beat. We picked it on validation MAE (46.52 bps) over two other simple candidates, today's range (47.66) and the 20-day mean (55.99).

**Reference models: HAR and friends.** HAR is the standard econometric benchmark here: a linear regression of the next range on the daily, 5-day and 20-day mean ranges. We fit three versions on the training split (plain, in logs, and with VIX added), plus a scaled VIX forecast and a training-median forecast. They have no hyperparameters to tune. If a neural net can't beat a three-variable regression, that's worth knowing.

**Ridge regression.** A linear model with L2 shrinkage, basically a regularized, bigger HAR. We chose it to test whether a weighted sum of the features is enough, and the shrinkage helps because the volatility features are highly correlated. It is fit on standardized features. We tuned the penalty α, the feature transform and whether to model the log of the target.

**RBF SVR.** A smooth kernel model whose ε-insensitive loss is close to absolute error, so it fits our metric and is less sensitive to crash days. It wasn't in our proposal; we added it as a different kind of nonlinear model that is cheap to train at this data size. It is also fit on standardized features. We tuned C, γ, ε and the same two transforms.

**XGBoost.** Boosted shallow trees that can pick up interactions, such as a low RSI combined with a high VIX. Trees are added at a learning rate of 0.03 until validation MAE stops improving for 40 rounds. We tuned the target and loss, tree depth, minimum child weight and the two regularization penalties.

**MLP (our selected approach).** A small PyTorch network with SiLU activations and dropout 0.15. It is trained with AdamW and early stopping (patience 25), and predictions are averaged over five fixed seeds so the result doesn't depend on one lucky initialization. We tuned the target and loss, layer sizes, weight decay, the feature transform and an optional linear skip connection.

**Training rules.** Scalers and weights are fit on Training only. Hyperparameters, early stopping and the choice of main model use Validation MAE only, and we did not refit on Training + Validation afterwards. Development and test results never entered the search. We searched 876 configurations in total:

| Family | Per feature set | Total | Grid |
|---|---:|---:|---|
| Ridge | 32 | 96 | feature mode {raw, log_pos} × log target {yes, no} × α ∈ {0.1, 1, 3, 10, 30, 100, 300, 1000} |
| RBF SVR | 160 | 480 | feature mode × log target × C ∈ {0.1, 0.5, 1, 3, 10} × γ ∈ {scale, 0.01, 0.03, 0.1} × ε ∈ {0.02, 0.08} |
| XGBoost | 72 | 216 | target mode {raw_l1, log_l1, log_l2} × max depth {2, 3, 4} × min child weight {15, 40} × λ {2, 10} × α {0, 1}; lr 0.03, subsample 0.75, colsample 0.8, up to 1000 trees, early stop after 40 rounds |
| MLP | 28 | 84 | 24 with log_pos features: target mode {log_l1, log_l2, raw_l1} × hidden layers {(32), (64, 32)} × weight decay {0.001, 0.01} × linear skip {yes, no}; plus 4 with raw features: {log_l1, raw_l1} × the same hidden layers, with weight decay 0.01 and the skip on; lr 0.003, batch 256, up to 250 epochs, patience 25, 5 seeds each |

**What validation picked.** The lowest validation MAE (38.14 bps) came from the **MLP on 14 features**: hidden layers 64 and 32, log-transformed inputs, raw target with L1 loss, weight decay 0.001, no skip connection. SVR (38.94), Ridge (39.06) and XGBoost (39.93) on 14 features were not far behind, so we wouldn't read much into which family "won."

![](results/figures/training_curves.png)

**Figure 1.** Training and validation error for the MLP [14] (left) and XGBoost [14] (right). Training error keeps falling after validation error stops improving, which is why we stop early.

### Approach innovation

*Optionally, highlight innovations in the proposed approach, such as feature or model design.*

- **Matching the model to the metric.** The target is heavily right-skewed (training mean 124.0 bps, median 94.2, maximum 1,193.3 on October 13, 2008). MAE is minimized by the median, not the mean. So we let the search choose between L1 loss on the raw target and models of the log target, which are both less dominated by crash days than squared error. Seven of the 12 selected models use the log target, and the selected MLP uses L1 loss.
- **Testing a linear shortcut.** Simple linear models like HAR already do well here, so we tried a skip connection that gives the MLP a direct linear path. Validation preferred the plain network for all three feature sets, so we left it out.
- **Nested feature design.** The three feature sets turn "do indicators and VIX help?" into an experiment we can actually measure, instead of putting everything into one model.

## 3. Data

### Data design

*What are your data sources? How did you collect the training and test data? How did you curate it and organize it into train/val/test sets?*

**Sources.** We collected everything from public market-data endpoints; nothing came from Kaggle or a dataset prepared for ML. SPY daily prices and volume are from the Yahoo Finance chart API. We use the quoted prices, not the dividend-adjusted close, because the target depends on the intraday high and low. The VIX daily close is from Cboe's VIX history file. The history starts January 3, 2005, and we downloaded the 2026 test data separately on December 6, 2026.

**Labels.** No human annotation is needed. Each label is computed from the next session's high and low with the formula in Section 1.

**Splits.** We split by the date being predicted, in time order, never randomly:

| Split | Target dates | Samples | Used for |
|---|---|---:|---|
| Training | Apr 1, 2005 – Dec 31, 2018 | 3,462 | Fitting scalers and model weights |
| Validation | Jan 3, 2019 – Dec 31, 2021 | 756 | Choosing hyperparameters, early stopping, primary model, baseline |
| Development | Jan 4, 2022 – Dec 31, 2025 | 1,002 | Historical out-of-sample check, not used for selection |
| Test | Jan 2, 2026 – Oct 30, 2026 | 209 | Final evaluation, scored once |

The first 60 sessions only provide history for the rolling features, so the first usable target is April 1, 2005. We also dropped the two pairs whose features and target fell in different historical splits. We had already looked at 2022–2025 results in our pilot, so we call that period development, not a clean test. The average daily range is similar in training (124.0 bps), validation (122.7) and development (124.8). The 2026 test period is much calmer (95.3) and covers January through October, not the full year.

### Data innovation/effort

*Explain any particular innovative or effortful aspects of data procurement.*

Downloading daily prices is easy. The effort went into making sure the evaluation data is complete and doesn't leak the future.

- **We built the task and the labels ourselves.** The target, the features and the 2026 evaluation set were all constructed from raw records for this project.
- **Frozen before collection.** The models, preprocessing and scoring code were frozen and hashed before we downloaded any 2026 data, and we scored it once.
- **Traceable downloads.** Each 2026 download stores its exact URL, retrieval time, byte count and SHA-256 hash, so anyone can check that the files we scored are the files we downloaded.
- **Calendar check.** We compared coverage with the NYSE's published 2026 holiday calendar. All 209 scheduled sessions were there, and no rows were dropped for a missing VIX value.
- **No look-ahead.** Every feature is known at prediction time. If a same-day VIX value had been missing, the rule was to drop the row, never to fill it from a later day.
- **Feature reproduction.** We recomputed all 5,220 historical feature rows from the raw files and checked that they matched the tables used for training.

## 4. Experiments & Analysis

### Experiments

*Describe your metrics and present your tables or plots of results.*

**Metrics.** Our main metric is mean absolute error (MAE) in bps, because we didn't want a handful of crash days to decide everything. We also report RMSE and bias (prediction minus truth). In the proposal we set a success bar before seeing 2026: the selected model must cut MAE by at least 5% versus the simple baseline, **and** the 95% interval for the improvement must exclude zero. Intervals come from a paired moving-block bootstrap (20-session blocks, 2,000 resamples), because errors on nearby days are related and an ordinary bootstrap could make the intervals look too narrow.

**Table 1. All methods (bps).** Lower MAE and RMSE are better; positive bias means overprediction.

| Method | Features | Validation MAE | Development MAE | 2026 test MAE | Test RMSE | Test bias |
|---|---:|---:|---:|---:|---:|---:|
| baseline_mean5 (reference) | – | 46.52 | 42.71 | 32.89 | 46.27 | −0.54 |
| baseline_mean20 | – | 55.99 | 46.76 | 33.58 | 46.11 | −0.69 |
| baseline_persistence | – | 47.66 | 49.94 | 41.07 | 55.99 | −0.31 |
| baseline_train_median | – | 62.19 | 55.00 | 35.66 | 47.69 | −1.08 |
| baseline_vix_implied | – | 48.64 | 40.47 | 34.09 | 44.18 | +11.51 |
| har | – | 44.01 | 41.72 | 32.95 | 44.84 | +1.60 |
| har_log | – | 43.34 | 40.45 | 31.60 | 44.53 | −6.43 |
| har_vix | – | 45.87 | 39.73 | 34.39 | 45.23 | +13.74 |
| Ridge | 7 | 43.83 | 40.44 | 31.54 | 44.48 | −6.76 |
| Ridge | 13 | 40.80 | 38.38 | 30.37 | 42.78 | −4.64 |
| Ridge | 14 | 39.06 | 37.34 | 32.19 | 44.17 | +0.75 |
| SVR (RBF) | 7 | 42.77 | 40.36 | 31.71 | 45.06 | −8.97 |
| SVR (RBF) | 13 | 40.29 | 38.53 | 30.77 | 43.91 | −8.84 |
| SVR (RBF) | 14 | 38.94 | 37.50 | 30.49 | 42.89 | −2.51 |
| XGBoost | 7 | 43.64 | 40.38 | 31.48 | 44.73 | −6.61 |
| XGBoost | 13 | 41.31 | 38.65 | 30.32 | 42.87 | −4.52 |
| XGBoost | 14 | 39.93 | 36.99 | 31.12 | 42.60 | +3.78 |
| MLP | 7 | 41.96 | 40.35 | 31.82 | 45.09 | −8.48 |
| MLP | 13 | 39.08 | 38.20 | 30.54 | 43.35 | −7.65 |
| **MLP (primary)** | **14** | 38.14 | 37.39 | 30.49 | 42.81 | −2.79 |

**Table 2. The selected model, MLP [14], against the 5-day mean**

| Period | Sessions | Baseline MAE | MLP [14] MAE | Reduction | 95% interval for gain (bps) |
|---|---:|---:|---:|---:|---|
| Validation, 2019–2021 | 756 | 46.52 | 38.14 | 18.01% | [+5.55, +11.48] |
| Development, 2022–2025 | 1,002 | 42.71 | 37.39 | 12.46% | [+2.93, +8.46] |
| **Test, 2026** | **209** | **32.89** | **30.49** | **7.30%** | **[−0.26, +5.47]** |

![](report_figures/test_gain_intervals.png)

**Figure 2.** Improvement over the 5-day mean on the 2026 test set, with 95% intervals. Red is the model picked by validation.

**Table 3. Effect of adding features (gain in bps).** Positive means lower error. A star means the 95% interval excludes zero.

| Family | Dev. gain 7→13 | Dev. gain 13→14 | 2026 gain 7→13 | 2026 gain 13→14 |
|---|---:|---:|---:|---:|
| Ridge | +2.06* | +1.04 | +1.17 | −1.82 |
| SVR | +1.83* | +1.03* | +0.94 | +0.28 |
| XGBoost | +1.74* | +1.65* | +1.16 | −0.80 |
| MLP | +2.15* | +0.82* | +1.28 | +0.05 |

**Table 4. Results by 2026 period (MAE in bps)**

| 2026 period | Sessions | Baseline MAE | MLP [14] MAE | Reduction |
|---|---:|---:|---:|---:|
| Q1 | 61 | 37.35 | 34.34 | 8.05% |
| Q2 | 62 | 40.12 | 35.45 | 11.64% |
| Q3 | 64 | 23.12 | 22.88 | 1.04% |
| October (partial Q4) | 22 | 28.58 | 27.95 | 2.20% |

![](report_figures/test_timeseries.png)

**Figure 3.** Actual next-day range (gray), 5-day mean (blue) and MLP [14] (red) over the test period.

**Supplementary retraining.** After seeing the 2026 results, we reran the whole search with training on 2005–2023 and validation on 2024–2025. Validation again picked MLP [14], and the 2026 result barely changed: 30.56 bps, a 7.08% reduction, interval [−0.66, +5.64]. Because we had already seen 2026 by then, this is a robustness check, not a fresh test.

### Conclusions

*What can you conclude about the effectiveness of your proposed approach and design decisions?*

1. **The model looked strong on past data but didn't pass our bar on new data.** MLP [14] cut development MAE by 12.46%, with an interval clearly above zero. On the 2026 test it cut MAE from 32.89 to 30.49 bps (7.30%), which is more than the 5% we asked for, but the interval [−0.26, +5.47] includes zero (Table 2). By our own rule this is not a success, and we'd rather say so than move the goalposts.
2. **No learned model is significantly better than the baseline on 2026.** All 12 had lower MAE than the 5-day mean, but every interval includes zero (Figure 2). On development all 12 intervals were above zero. XGBoost [13] had the lowest 2026 error (30.32 bps), but it wasn't the validation pick. In the supplementary retraining its interval did exclude zero (8.17% reduction, [+0.29, +5.22]), which we treat as exploratory.
3. **HAR is a tough reference.** On 2026, MLP [14] beat plain HAR by 2.47 bps [+0.44, +5.04] and HAR with VIX by 3.91 bps [+2.22, +5.51]. Against HAR in logs the gain was only 1.12 bps [−0.68, +3.30], so we can't separate the two. These comparisons are not corrected for multiple testing.
4. **Indicators and VIX helped on past data, but 2026 doesn't confirm it.** On development, the indicators helped all four families and VIX helped three of the four significantly (Table 3). On 2026 the indicators still pointed the right way (about 0.9 to 1.3 bps), VIX was mixed, and none of the eight gains was significant.
5. **The gain comes from the volatile part of the year.** It was 8 to 12% in the first two quarters and 1 to 2% after that (Table 4). After a spike, the 5-day mean stays high for about a week while the model comes down faster (see mid June in Figure 3). The model had the smaller error on 110 of 209 days, so it isn't a little better every day. Neither method sees shocks coming: on June 9 the actual range was 330.9 bps, the model said 98.0 and the baseline said 107.3.

**Limitations.** The test set has only 209 days and most were calm, which makes a 2 to 3 bps gain hard to detect. The final models also never trained on anything after 2018, although the supplementary retraining suggests that wasn't the main problem. Next we would test on sessions from November 2026 onward, retrain on a rolling window and predict an interval instead of a single number.

### Experimental Thoroughness and Innovation

*If you believe your experimental process was especially thorough or innovative in some way, explain.*

- **A success rule set in advance.** We fixed the metric, the 5% threshold and the interval requirement in the proposal, and we reported a miss when the result missed.
- **Strong references.** We compared against five reference models on top of three simple baselines. Against today's range alone, our model would look more than 10 bps better, which is far more flattering than the 2.40 bps we actually measured.
- **Intervals that respect time.** Every comparison uses the same 209 dates and block resampling, not just a table of averages.
- **We looked into why the gain shrank.** The improvement fell from 12.46% in 2022–2025 to 7.30% in 2026. We grouped days by recent volatility (chosen after the fact, so exploratory). The gain on high-volatility days held up (9.62 vs. 9.78 bps), but low-volatility days, where the model has basically no edge, went from 24.95% to 43.06% of sessions.
- **Reproducible.** The repository has all 12 trained models, the log of all 876 configurations, every prediction and the scoring code, with file hashes recorded before the 2026 data was collected. 27 automated tests passed before that collection.

## 5. Video

[TODO: publicly viewable video link]

## 6. Acknowledgments / Attribution

### Link to your code

<https://github.com/AndyZhu2001/CS441FinalProject/tree/jerry/final-report>

### Link to your data

Training, validation and development data: [part_b_handoff.zip](https://github.com/AndyZhu2001/CS441FinalProject/blob/jerry/final-report/part_b_handoff.zip)

2026 test data: [data/final_2026](https://github.com/AndyZhu2001/CS441FinalProject/tree/jerry/final-report/data/final_2026)

Supplementary retraining package (zip): [CS441_Team_Handoff_2026-12-08.zip](https://github.com/AndyZhu2001/CS441FinalProject/blob/jerry/final-report/handoffs/2026-12-08/CS441_Team_Handoff_2026-12-08.zip)

Raw 2026 downloads: [data/final_2026/raw](https://github.com/AndyZhu2001/CS441FinalProject/tree/jerry/final-report/data/final_2026/raw)

### External citations or resources

- SPY prices: Yahoo Finance. VIX: Cboe. Trading calendar: NYSE.
- Corsi, F. (2009). "A Simple Approximate Long-Memory Model of Realized Volatility." *Journal of Financial Econometrics*, 7(2), 174–196.
- Software: Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, PyTorch, Matplotlib.
- We used AI assistants for coding and for drafting this report.

### Group member contributions

- **Mingru Zhu:** project setup and data collection pipeline (SPY and VIX downloads, feature construction, data protocol); 2026 test-data collection with the frozen preparation and one-time scoring; the retrained train/validation/test experiment and its handoff package; slides.
- **Jiaming Xu (GitHub `flashfire1001`):** model training pipeline for Ridge, RBF SVR, XGBoost and MLP; hyperparameter search; saving and reloading models; training diagnostics; a written training and results report (`training/REPORT.md`) that this report draws on.
- **Jianrui (Jerry) Zhang:** evaluation framework (metrics, paired moving-block bootstrap, data and prediction integrity checks, comparison tables); simple baselines and the HAR, HAR-log, HAR-VIX and VIX-implied reference models; code review of the training branch; putting together this final report in the course template.

### Did group members contribute roughly equally or unequally?

Roughly equally.
