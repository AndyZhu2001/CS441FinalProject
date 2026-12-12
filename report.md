# CS 441 - Final Project

**Project title:** Forecasting SPY's Next-Day Trading Range with Machine Learning

| Group Member Names | NetIDs |
|:---|:---|
| Jianrui (Jerry) Zhang | jerry12 |
| Mingru (Andy) Zhu | [TODO: NetID] |
| [TODO: name] | [TODO: NetID] |

## 1. Problem Description

### Motivation

*What is the purpose of your machine learning model or application? What problem does it address?*

After the market closes, people who hold SPY (the S&P 500 ETF) often want to know whether tomorrow will be a quiet day or a wild one. Our model takes the market data available at today's close and predicts one number: how wide SPY's high-to-low range will be in the next trading session. We also wanted to test something we were curious about: do the indicators traders love (RSI, MACD, Bollinger bands, volume) and the VIX tell you anything about tomorrow's range that recent volatility doesn't already tell you?

### Use case

*Who is the intended user? When would it be used? What is the benefit?*

The user is an individual investor planning the next day after the 4 PM ET close. They would see something like "expected range for Monday: about 160 bps, versus 139 bps from the 5-day average," which could affect how tight they set a stop or how large a position they hold. What we built is a proof of concept (the data, training and scoring pipeline), not a finished app. It doesn't predict direction or exact prices, and we never tested whether it makes money.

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
| **MLP [14] forecast** | 82.8 | 160.8 |
| **Actual next-day range** | 85.4 | 261.2 |

In the quiet example the model landed within 3 bps of the truth. In the volatile one both forecasts fell well short, but the model leaned the right way.

## 2. ML Approach

### Approach design

*For each baseline and proposed approach: what is the model and features; why it was chosen; how it is trained; what hyperparameters need to be tested.*

**Feature sets.** Every learned model was trained on three nested feature sets, so going from 7 to 13 to 14 shows directly what each group adds.

| Set | Features | Idea |
|---|---|---|
| **7** (history) | today's log range; mean log range over 5/20/60 days; std. dev. of daily log returns over 5/20/60 days | How volatile has SPY been recently, at three time scales? |
| **13** (+ technical) | the 7 above + ATR14 / price, Bollinger band width (20), RSI14, MACD histogram / price, 5-day / 20-day volume ratio, volume z-score | The indicators traders actually look at |
| **14** (+ VIX) | the 13 above + VIX close | The options market's own forward-looking volatility estimate |

**Baseline: 5-day mean range.** This predicts that tomorrow's range equals the average of the last five, with nothing to fit. Volatility is very persistent, so this is already a decent forecast and a fair thing to beat. We picked it on validation MAE (39.50 bps) over two other simple candidates, today's range (42.72) and the 20-day mean (44.73).

**Reference models: HAR and friends.** HAR is the standard econometric benchmark here: a linear regression of the next range on the daily, 5-day and 20-day mean ranges. We fit three versions on the training split (plain, in logs, and with VIX added), plus a scaled VIX forecast and a training-median forecast. They have no hyperparameters to tune. If a neural net can't beat a three-variable regression, that's worth knowing.

**Ridge regression.** A linear model with L2 shrinkage, basically a regularized, bigger HAR. We chose it to test whether a weighted sum of the features is enough, and the shrinkage helps because the volatility features are highly correlated. It is fit on standardized features. We tuned the penalty α, the feature transform and whether to model the log of the target.

**RBF SVR.** A smooth kernel model whose ε-insensitive loss is close to absolute error, so it fits our metric and is less sensitive to crash days. It wasn't in our proposal; we added it as a different kind of nonlinear model that is cheap to train at this data size. It is also fit on standardized features. We tuned C, γ, ε and the same two transforms.

**XGBoost.** Boosted shallow trees that can pick up interactions, such as a low RSI combined with a high VIX. Trees are added at a learning rate of 0.03 until validation MAE stops improving for 40 rounds. We tuned the target and loss, tree depth, minimum child weight and the two regularization penalties.

**MLP (our selected approach).** A small PyTorch network with SiLU activations and dropout 0.15. It is trained with AdamW and early stopping (patience 25), and predictions are averaged over five fixed seeds so the result doesn't depend on one lucky initialization. We tuned the target and loss, layer sizes, weight decay, the feature transform and an optional linear skip connection.

**Training rules.** Scalers and weights are fit on Training only. Hyperparameters, early stopping and the choice of main model use Validation MAE only, and we did not refit on Training + Validation afterwards. We searched 876 configurations in total, about 10.2 minutes of compute:

| Family | Per feature set | Total | Grid |
|---|---:|---:|---|
| Ridge | 32 | 96 | feature mode {raw, log_pos} × log target {yes, no} × α ∈ {0.1, 1, 3, 10, 30, 100, 300, 1000} |
| RBF SVR | 160 | 480 | feature mode × log target × C ∈ {0.1, 0.5, 1, 3, 10} × γ ∈ {scale, 0.01, 0.03, 0.1} × ε ∈ {0.02, 0.08} |
| XGBoost | 72 | 216 | target mode {raw_l1, log_l1, log_l2} × max depth {2, 3, 4} × min child weight {15, 40} × λ {2, 10} × α {0, 1}; lr 0.03, subsample 0.75, colsample 0.8, up to 1000 trees, early stop after 40 rounds |
| MLP | 28 | 84 | 24 with log_pos features: target mode {log_l1, log_l2, raw_l1} × hidden layers {(32), (64, 32)} × weight decay {0.001, 0.01} × linear skip {yes, no}; plus 4 with raw features: {log_l1, raw_l1} × the same hidden layers, with weight decay 0.01 and the skip on; lr 0.003, batch 256, up to 250 epochs, patience 25, 5 seeds each |

**What validation picked.** The lowest validation MAE (31.67 bps) came from the **MLP on 14 features**: hidden layers 64 and 32, linear skip on, raw features, log target with L1 loss, weight decay 0.01. The race was close. Ridge, SVR and XGBoost on 14 features were all within 0.36 bps, so we wouldn't read much into which family "won."

### Approach innovation

*Optionally, highlight innovations in the proposed approach, such as feature or model design.*

- **Matching the model to the metric.** The target is heavily right-skewed (training mean 126.0 bps, median 96.9, maximum 1,193.3 on October 13, 2008). MAE is minimized by the median, not the mean. So we let the search try log targets and L1 losses, since predicting in logs and exponentiating aims at the median. All 12 selected models ended up using the log target.
- **Linear skip connection.** HAR shows that simple linear structure already explains a lot here. The skip gives the MLP a direct linear path, so the hidden layers only need to learn what the linear part misses. Validation chose it for the 7- and 14-feature MLPs, but not for the 13-feature one.
- **Nested feature design.** The three feature sets turn "do indicators and VIX help?" into an experiment we can actually measure, instead of putting everything into one model.

## 3. Data

### Data design

*What are your data sources? How did you collect the training and test data? How did you curate it and organize it into train/val/test sets?*

**Sources.** We collected everything from public market-data endpoints; nothing came from Kaggle or a dataset prepared for ML. SPY daily prices and volume are from the Yahoo Finance chart API. We use the quoted prices, not the dividend-adjusted close, because the target depends on the intraday high and low. The VIX daily close is from Cboe's VIX history file. The history starts January 3, 2005, and we downloaded the 2026 test data separately on December 6, 2026.

**Labels.** No human annotation is needed. Each label is computed from the next session's high and low with the formula in Section 1.

**Splits.** We split by the date being predicted, in time order, never randomly:

| Split | Target dates | Samples | Used for |
|---|---|---:|---|
| Training | Apr 1, 2005 – Dec 29, 2023 | 4,720 | Fitting scalers and model weights |
| Validation | Jan 2, 2024 – Dec 31, 2025 | 502 | Choosing hyperparameters, early stopping, primary model, baseline |
| Test | Jan 2, 2026 – Oct 30, 2026 | 209 | Final evaluation only |

The first 60 sessions only provide history for the rolling features, so the first usable target is April 1, 2005. The three periods look quite different. Training includes 2008 and 2020 and is the most volatile (mean target 126.0 bps). Validation averages 104.9 bps, with one huge day (1,068.0 bps on April 9, 2025). The test period is the calmest (mean 95.3 bps, maximum 330.9 bps) and covers January through October, not the full year.

### Data innovation/effort

*Explain any particular innovative or effortful aspects of data procurement.*

Downloading daily prices is easy. The effort went into making sure the evaluation data is complete and doesn't leak the future.

- **We built the task and the labels ourselves.** The target, the features and the 2026 evaluation set were all constructed from raw records for this project.
- **Frozen before collection.** In our original experiment, the models, preprocessing and scoring code were frozen and hashed before we downloaded any 2026 data. Section 4 explains how a later retraining reused that test set.
- **Traceable downloads.** Each 2026 download stores its exact URL, retrieval time, byte count and SHA-256 hash, so anyone can check that the files we scored are the files we downloaded.
- **Calendar check.** We compared coverage with the NYSE's published 2026 holiday calendar. All 209 scheduled sessions were there, and no rows were dropped for a missing VIX value.
- **No look-ahead.** Every feature is known at prediction time. If a same-day VIX value had been missing, the rule was to drop the row, never to fill it from a later day.
- **Feature reproduction.** We recomputed all 5,220 historical feature rows from the raw files and checked that they matched the tables used in the original experiment.

## 4. Experiments & Analysis

### Experiments

*Describe your metrics and present your tables or plots of results.*

**Metrics.** Our main metric is mean absolute error (MAE) in bps, because we didn't want a handful of crash days to decide everything. We also report RMSE and bias (prediction minus truth). In the proposal we set a success bar before seeing 2026: the selected model must cut MAE by at least 5% versus the simple baseline, **and** the 95% interval for the improvement must exclude zero. Intervals come from a paired moving-block bootstrap (20-session blocks, 2,000 resamples), because errors on nearby days are related and an ordinary bootstrap could make the intervals look too narrow.

**We ran the experiment twice, and this matters for how to read the numbers.**

1. *Original.* We trained on 2005–2018, validated on 2019–2021 and used 2022–2025 for development. We then froze the MLP [14], collected 2026 and scored it once.
2. *Retrained.* That setup never trained on anything after 2018, so we reran the whole search with the splits in Section 3. Selection still used validation only, but we had already seen the 2026 results by then. **It is a supplementary experiment, not a fresh test.**

**Table 1. The two runs agree**

| Run | Primary | Test MAE | Baseline MAE | Reduction | 95% CI for gain (bps) | Success? |
|---|---|---:|---:|---:|---|---|
| Original (frozen, scored once) | MLP [14] | 30.4872 | 32.8897 | 7.30% | [−0.2553, +5.4667] | No |
| Retrained (supplementary) | MLP [14] | 30.5628 | 32.8897 | 7.08% | [−0.6592, +5.6406] | No |

All remaining results are from the retrained experiment unless we say otherwise.

**Table 2. All methods (bps).** Lower MAE and RMSE are better; positive bias means overprediction.

| Method | Features | Validation MAE | Test MAE | Test RMSE | Test bias |
|---|---:|---:|---:|---:|---:|
| baseline_mean5 (reference) | – | 39.50 | 32.89 | 46.27 | −0.54 |
| baseline_mean20 | – | 44.73 | 33.58 | 46.11 | −0.69 |
| baseline_persistence | – | 42.72 | 41.07 | 55.99 | −0.31 |
| baseline_train_median | – | 45.87 | 36.27 | 47.71 | +1.58 |
| baseline_vix_implied | – | 38.08 | 33.52 | 43.82 | +10.00 |
| har | – | 37.79 | 33.17 | 45.03 | +1.91 |
| har_log | – | 36.34 | 31.71 | 44.56 | −6.26 |
| har_vix | – | 36.00 | 33.52 | 44.55 | +11.24 |
| Ridge | 7 | 36.34 | 31.67 | 44.55 | −6.52 |
| Ridge | 13 | 33.20 | 30.84 | 43.41 | −5.98 |
| Ridge | 14 | 32.01 | 31.67 | 43.61 | −0.25 |
| SVR (RBF) | 7 | 35.03 | 31.81 | 45.23 | −8.97 |
| SVR (RBF) | 13 | 33.14 | 30.36 | 43.72 | −10.22 |
| SVR (RBF) | 14 | 32.01 | 30.71 | 43.22 | −4.65 |
| XGBoost | 7 | 36.01 | 31.57 | 44.69 | −6.93 |
| XGBoost | 13 | 34.11 | 30.20 | 42.66 | −4.26 |
| XGBoost | 14 | 32.03 | **30.17** | **42.06** | +0.57 |
| MLP | 7 | 35.26 | 31.68 | 45.10 | −8.79 |
| MLP | 13 | 32.70 | 30.49 | 43.25 | −7.63 |
| **MLP (primary)** | **14** | **31.67** | 30.56 | 42.77 | −2.43 |

![](report_figures/test_gain_intervals.png)

**Figure 1.** Improvement over the 5-day mean on the 2026 test set, with 95% intervals. Red is the model picked by validation.

**Table 3. Effect of adding features.** Positive test gain means lower error.

| Family | Val MAE 7 → 13 → 14 | Test gain 7→13 (bps) | Test gain 13→14 (bps) |
|---|---|---:|---:|
| Ridge | 36.34 → 33.20 → 32.01 | +0.84 | −0.84 |
| SVR | 35.03 → 33.14 → 32.01 | +1.45 | −0.35 |
| XGBoost | 36.01 → 34.11 → 32.03 | +1.36 | +0.03 |
| MLP | 35.26 → 32.70 → 31.67 | +1.19 | −0.07 |

All eight paired 95% intervals behind the test columns include zero.

**Table 4. Results by 2026 period (MAE in bps)**

| 2026 period | Sessions | Baseline MAE | MLP [14] MAE | Reduction |
|---|---:|---:|---:|---:|
| Q1 | 61 | 37.35 | 33.97 | 9.05% |
| Q2 | 62 | 40.12 | 35.24 | 12.16% |
| Q3 | 64 | 23.12 | 23.49 | −1.60% |
| October (partial Q4) | 22 | 28.58 | 28.52 | 0.20% |

![](report_figures/test_timeseries.png)

**Figure 2.** Actual next-day range (gray), 5-day mean (blue) and MLP [14] (red) over the test period.

### Conclusions

*What can you conclude about the effectiveness of your proposed approach and design decisions?*

1. **The model points the right way but doesn't pass our bar.** MLP [14] cut test MAE from 32.89 to 30.56 bps (7.08%), which is more than the 5% we asked for. But the 95% interval for the gain is [−0.66, +5.64] bps and includes zero. The original run ended the same way (Table 1). By our own rule this is not a success, and we'd rather say so than move the goalposts.
2. **Only one learned model is significantly better than the baseline, and we treat it as exploratory.** XGBoost [13] improved by 8.17% with an interval of [+0.29, +5.22] bps (Figure 1). It wasn't the validation pick, and it was one of many comparisons with no correction. Switching to it after seeing the test results would be cherry-picking.
3. **HAR is a tough reference.** MLP [14] beat plain HAR by 2.61 bps [+0.40, +5.32] and HAR with VIX by 2.96 bps [+1.62, +4.30]. Against HAR in logs the gain was only 1.14 bps [−0.85, +3.54], so we can't separate the two. These comparisons are also uncorrected.
4. **Indicators and VIX are promising, not proven.** Both groups lowered validation MAE for every family (Table 3). On the test set the indicators still pointed the right way (about 0.8 to 1.5 bps), but no gain was significant, and VIX added essentially nothing.
5. **The gain comes from the volatile part of the year.** It was 9 to 12% in the first two quarters and about zero after that (Table 4). After a spike, the 5-day mean stays high for about a week while the model comes down faster (see mid June in Figure 2). The model had the smaller error on only 108 of 209 days, so it isn't a little better every day. Neither method sees shocks coming: on June 9 the actual range was 330.9 bps, the model said 100.5 and the baseline said 107.3.

**Limitations.** The test set has only 209 days and most were calm, which makes a 2 to 3 bps gain hard to detect. Confirming the XGBoost [13] result would need data from November 2026 onward. Next we would retrain on a rolling window and predict an interval instead of a single number.

### Experimental Thoroughness and Innovation

*If you believe your experimental process was especially thorough or innovative in some way, explain.*

- **A success rule set in advance.** We fixed the metric, the 5% threshold and the interval requirement in the proposal, and we reported a miss when the result missed.
- **Strong references.** We compared against five reference models on top of three simple baselines. Against today's range alone, our model would look more than 10 bps better, which is far more flattering than the 2.33 bps we actually claim.
- **Intervals that respect time.** Every comparison uses the same 209 dates and block resampling, not just a table of averages.
- **We looked into why the gain shrank.** In the original run the improvement fell from 12.5% in 2022–2025 to 7.30% in 2026. We grouped days by recent volatility (chosen after the fact, so exploratory). The gain on high-volatility days held up (9.62 vs. 9.78 bps), but low-volatility days, where the model has basically no edge, went from 24.95% to 43.06% of sessions.
- **Reproducible.** The package has all 12 models, the log of all 876 configurations, every test prediction and a script that regenerates the test predictions. The saved and regenerated predictions matched exactly. In the original run, 27 automated tests passed before we collected the 2026 data.

## 5. Video

[TODO: publicly viewable video link]

## 6. Acknowledgments / Attribution

### Link to your code

<https://github.com/AndyZhu2001/CS441FinalProject/tree/jerry/final-report>

### Link to your data

Processed data for all splits, trained models and results (zip): [CS441_Team_Handoff_2026-12-08.zip](https://github.com/AndyZhu2001/CS441FinalProject/blob/jerry/final-report/handoffs/2026-12-08/CS441_Team_Handoff_2026-12-08.zip)

Raw 2026 downloads: [data/final_2026/raw](https://github.com/AndyZhu2001/CS441FinalProject/tree/jerry/final-report/data/final_2026/raw)

### External citations or resources

- SPY prices: Yahoo Finance. VIX: Cboe. Trading calendar: NYSE.
- Corsi, F. (2009). "A Simple Approximate Long-Memory Model of Realized Volatility." *Journal of Financial Econometrics*, 7(2), 174–196.
- Software: Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, PyTorch, Matplotlib.
- We used AI assistants for coding and for drafting this report.

### Group member contributions

- **Mingru (Andy) Zhu:** project setup and data collection pipeline (SPY and VIX downloads, feature construction, data protocol); 2026 test-data collection with the frozen preparation and one-time scoring; the retrained train/validation/test experiment and its handoff package; slides.
- **[TODO: name] (GitHub `flashfire1001`):** model training pipeline for Ridge, RBF SVR, XGBoost and MLP; hyperparameter search; saving and reloading models; training diagnostics.
- **Jianrui (Jerry) Zhang:** evaluation framework (metrics, paired moving-block bootstrap, data and prediction integrity checks, comparison tables); simple baselines and the HAR, HAR-log, HAR-VIX and VIX-implied reference models; code review of the training and evaluation branches; this report.

### Did group members contribute roughly equally or unequally?

[TODO: the group decides and fills this in]
