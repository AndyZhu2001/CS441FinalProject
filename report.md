# Forecasting SPY's Next-Day Trading Range with Machine Learning

CS 441 Final Project Report, Fall 2026

**Team:** Jianrui (Jerry) Zhang / jerry12, Mingru (Andy) Zhu / [NetID], [Name / NetID]

**Code and data:** https://github.com/AndyZhu2001/CS441FinalProject (branch `retrained-team-handoff-2026-12-08`; the full package with data, models and results is `handoffs/2026-12-08/CS441_Team_Handoff_2026-12-08.zip`)

---

## 1. Problem Description

### 1.1 Goal and motivation

After the market closes, a lot of people who hold SPY (the S&P 500 ETF) ask themselves some version of the same question: is tomorrow going to be a quiet day or a wild one? That question isn't about direction. It's about how far the price is likely to travel between its high and its low. Someone who sets stop-loss orders, sizes a position, or just wants to know whether to keep an eye on their phone tomorrow cares about that number.

Our application takes the market data available at today's close and produces one number: how wide we expect SPY's high-to-low range to be in the next trading session. It shows that estimate next to a simple rule of thumb (the average range of the last five days), so the user can see whether the model thinks tomorrow will be calmer or rougher than the recent past.

We were mainly curious about one thing. Traders love technical indicators (RSI, MACD, Bollinger bands, volume spikes) and the VIX. Do any of these actually tell you something about tomorrow's range that recent volatility doesn't already tell you? A clean, measurable target makes that question testable, since every finished trading day gives us a ground-truth label for free.

### 1.2 Use case

The intended user is an individual investor who looks at SPY after 4 PM ET while planning the next day. A typical use looks like this: on a Friday evening the user would run the model on the latest SPY and VIX closes and see something like "expected range for Monday: about 160 bps, versus 139 bps from the 5-day average." That tells them the model expects a bigger-than-recent move, which might change how tight they set a stop or whether they hold a leveraged position over the weekend.

What we built is a proof of concept: the data, training and scoring pipeline, not a finished app with a live interface. We also want to be upfront about what the forecast is not. It does not say whether SPY will go up or down, it does not give the exact high and low prices, and it is not a trading strategy. We never tested profitability, and nothing in this report should be read as a claim about making money.

### 1.3 Formulation as a machine learning problem

This is a supervised regression problem on a daily time series.

- **Input (at the close of day *t*):** a vector of 7, 13 or 14 numerical features computed only from SPY and VIX data published by that close (details in Section 3.3).
- **Output:** one nonnegative number, the next session's log range in basis points:

  `target_bps = 10000 × ln(High[t+1] / Low[t+1])`

  A value of 100 bps means the high was about 1% above the low.
- **Metric:** mean absolute error (MAE) in bps. We picked MAE over RMSE as the main metric because daily ranges have a long right tail (crash days), and we didn't want a handful of extreme days to decide everything. RMSE and mean bias (prediction minus truth) are reported as secondary metrics.
- **Success criterion (fixed in the proposal):** the selected model must cut MAE by at least 5% relative to the validation-selected simple baseline on our own collected 2026 test data, *and* the paired 95% bootstrap interval for the MAE difference must exclude zero. We set the bar this way on purpose so that a lucky point estimate alone wouldn't count as success.

---

## 2. ML Approach

### 2.1 Baselines

We think the baseline is the most important design choice in a project like this. Volatility is very persistent, so "tomorrow looks like the last few days" is already a decent forecast, and an ML model has to beat that, not a straw man.

**Simple baseline candidates** (no fitting): persistence (today's range), the 5-day mean range, and the 20-day mean range. We picked whichever had the lowest validation MAE. The 5-day mean won (validation MAE 39.50 bps, vs. 42.72 for persistence and 44.73 for the 20-day mean), so `baseline_mean5` is the reference for every comparison below.

**Stronger reference models**, fitted on the training split only and never used for selection:

- `baseline_train_median`: always predict the training-set median.
- `baseline_vix_implied`: c · VIX / √252, with c fit by least absolute deviation.
- `har`: the HAR model from the volatility literature, an OLS regression of the next range on the daily, 5-day and 20-day mean ranges.
- `har_log`: the same regression in logs, so exp(fit) estimates a conditional median.
- `har_vix`: HAR plus the same-day VIX close.

We added the HAR family partway through because it's the standard econometric benchmark for this kind of forecasting. If a neural net can't beat a three-variable linear regression, that's worth knowing.

### 2.2 Learned models

We compared four model families. The proposal named Ridge, XGBoost and an MLP; we added RBF SVR during development because it is a different kind of nonlinear model and is cheap to train at this data size.

| Family | Why we included it |
|---|---|
| **Ridge** | Linear model with L2 shrinkage. Tells us whether a weighted sum of features is enough. Basically a regularized, bigger HAR. |
| **RBF SVR** | Smooth kernel nonlinearity with an ε-insensitive (L1-like) loss, which fits an MAE objective and is less sensitive to outliers. |
| **XGBoost** | Gradient-boosted shallow trees. Can pick up interactions, e.g. a low RSI combined with a high VIX. |
| **MLP** | Small PyTorch network (SiLU activations, dropout 0.15, AdamW, gradient clipping), with an optional linear skip connection from input to output. Predictions are averaged over 5 fixed seeds (441 to 445) so that results don't depend on one lucky initialization. |

Each family was trained separately on all three feature sets (7, 13, 14), giving 12 trained configurations.

Two modelling details came straight out of looking at the training data. First, the target is heavily right-skewed: in the training split the mean is 126.0 bps, the median is 96.9 bps, and the maximum is 1,193.3 bps (October 13, 2008). Second, since our metric is MAE, the best constant forecast is the median rather than the mean. So for every family we let the search choose between modelling the raw target and modelling log(target), and for XGBoost and the MLP it could also choose between L1 and L2 loss on the log target; predicting in logs and exponentiating naturally aims at the conditional median. For Ridge, SVR and the MLP it could also choose between raw features and log-transformed positive features (`log_pos`). All outputs are clipped at zero, since a negative range makes no sense.

### 2.3 Training procedure and hyperparameters

The rules were simple and we tried hard not to break them:

1. Scalers, target statistics and model weights are fit on **Training only**.
2. Hyperparameters, early-stopping epochs/rounds and the choice of primary model are decided by **Validation MAE only**. Ties go to the first configuration in the grid.
3. The selected models are **not** refit on Training + Validation afterwards.
4. **Test** is used once, for scoring, after the selection is written down and hashed.

We searched 876 candidate configurations in total:

| Family | Per feature set | Total | Grid |
|---|---:|---:|---|
| Ridge | 32 | 96 | feature mode {raw, log_pos} × log target {yes, no} × α ∈ {0.1, 1, 3, 10, 30, 100, 300, 1000} |
| RBF SVR | 160 | 480 | feature mode × log target × C ∈ {0.1, 0.5, 1, 3, 10} × γ ∈ {scale, 0.01, 0.03, 0.1} × ε ∈ {0.02, 0.08} |
| XGBoost | 72 | 216 | target mode {raw_l1, log_l1, log_l2} × max depth {2, 3, 4} × min child weight {15, 40} × λ {2, 10} × α {0, 1}; lr 0.03, subsample 0.75, colsample 0.8, up to 1000 trees, early stop after 40 rounds |
| MLP | 28 | 84 | 24 with log_pos features: target mode {log_l1, log_l2, raw_l1} × hidden layers {(32), (64, 32)} × weight decay {0.001, 0.01} × linear skip {yes, no}; plus 4 with raw features: {log_l1, raw_l1} × the same hidden layers, with weight decay 0.01 and the skip on; lr 0.003, batch 256, up to 250 epochs, patience 25, 5 seeds each |

The whole search took about 10.2 minutes of compute.

The selected settings were fairly consistent. All three XGBoost winners and all three MLP winners used the log target with L1 loss. Ridge always preferred the log target (α = 0.1 with 7 features, α = 30 with 13 and 14). SVR picked C = 10 with small γ (0.01 or 0.03). XGBoost stayed shallow (depth 3 or 4).

**The primary model** turned out to be the **MLP on 14 features**: hidden layers 64 and 32, linear skip connection on, raw features, log target with L1 loss, weight decay 0.01, 5-seed average. Its validation MAE was 31.67 bps. To be honest, the race was close: Ridge [14] (32.01), SVR [14] (32.01) and XGBoost [14] (32.03) were all within 0.36 bps. With margins this small, we wouldn't read much into which family "won" validation.

---

## 3. Data

### 3.1 Sources and collection

We collected all data ourselves from public market-data endpoints. Nothing came from Kaggle or any dataset prepared for ML.

- **SPY daily OHLCV** from the Yahoo Finance chart API. We use the quoted open/high/low/close, not the dividend-adjusted close, because the target is about intraday high and low. History runs from January 3, 2005 to December 31, 2025.
- **VIX daily close** from Cboe's official VIX history file.

The 2026 test data was downloaded separately on December 6, 2026, *after* the original experiment's models, preprocessing and scoring code had been frozen (Section 4.1 explains the later retraining). Each 2026 download stores the exact URL, retrieval time, byte count and SHA-256 hash (`data/final_2026/raw/*.receipt.json`), so anyone can check that the files we scored are the files we downloaded.

The labels need no human annotation: each one is computed directly from the next session's high and low with the formula in Section 1.3.

### 3.2 Curation and checks

A few things we had to get right:

- **Trading calendar.** For 2026 we checked coverage against the NYSE's published 2026 holiday calendar. The test window (target dates January 1 to October 30, 2026) has 209 scheduled sessions, and we got all 209, with zero missing sessions and zero rows dropped for missing VIX.
- **No look-ahead.** Each row pairs features from `feature_date` with the label of the next session (`target_date`). The forecast is made after that day's SPY and VIX closes are published, so every feature is available at prediction time. If same-day VIX were ever missing, the rule was to drop the row, never to forward-fill or borrow a later value.
- **Splitting by target date.** Splits are defined by the date being predicted. For example, the first test prediction (January 2, 2026) uses December 31, 2025 features, which is fine because those were known at the time.
- **Warm-up.** The rolling features need history, so the first 60 sessions only serve as context; the first usable target date is April 1, 2005.
- **Feature reproduction.** Before scoring the test set, we recomputed all 5,220 historical feature rows from the raw files and checked they matched the tables the models were trained on, for all three feature sets.

### 3.3 Features

All features are computed in `data/features.py`.

| Set | Features | Idea |
|---|---|---|
| **7** (history) | today's log range; mean log range over 5/20/60 days; std. dev. of daily log returns over 5/20/60 days | How volatile has SPY been recently, at three time scales? |
| **13** (+ technical) | the 7 above + ATR14 / price, Bollinger band width (20), RSI14, MACD histogram / price, 5-day / 20-day volume ratio, volume z-score | The indicators traders actually look at |
| **14** (+ VIX) | the 13 above + VIX close | The options market's own forward-looking volatility estimate |

The sets are nested, so going from 7 to 13 to 14 shows directly what each group of features adds.

### 3.4 Dataset organization

| Split | Target dates | Samples | Used for |
|---|---|---:|---|
| Training | Apr 1, 2005 – Dec 29, 2023 | 4,720 | Fitting scalers and model weights |
| Validation | Jan 2, 2024 – Dec 31, 2025 | 502 | Choosing hyperparameters, early stopping, primary model, baseline |
| Test | Jan 2, 2026 – Oct 30, 2026 | 209 | Final evaluation only |

The three periods look quite different, and that matters later. Training covers 2008 and 2020, so it is the most volatile (mean target 126.0 bps). Validation includes the April 2025 tariff shock (the largest validation label is 1,068.0 bps on April 9, 2025) and has a mean of 104.9 bps. The 2026 test period is calmer still: mean 95.3 bps, median 85.4 bps, and the biggest day (June 9, 2026) only reached 330.9 bps. The test set only covers January through October, not the full year.

### 3.5 Example inputs and outputs

Two real test rows, rounded. Range features are shown in bps.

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

In the quiet example the model moved its forecast up from the 5-day average and ended up within 3 bps of the truth. In the volatile example both forecasts were well short of what happened, but the model (with VIX near 30 and RSI low) leaned the right way.

---

## 4. Experiments and Analysis

### 4.1 How the project actually unfolded

We think it's important to describe this honestly, because it affects how much weight the numbers can carry.

**Original experiment.** Our first setup trained on 2005–2018, validated on 2019–2021, and kept 2022–2025 as a development set. We looked at the development results during the pilot, so they can't count as a clean test. On development, the selected MLP [14] got 37.39 bps versus 42.71 for the 5-day mean (12.5% lower), with a confidence interval well clear of zero. We then froze that model and all scoring code, collected the 2026 data, and scored it exactly once. Result: **30.49 bps vs. 32.89 bps, a 7.30% reduction, but the 95% interval for the gain was [−0.26, +5.47] bps, so it touched zero.** By our own rule, that's a fail.

**Retrained experiment (the main numbers below).** The original split left 2022–2025 out of both training and tuning, so the models had never fit anything after 2018. We reran the full 876-configuration search with a plain train / validation / test split (2005–2023 / 2024–2025 / 2026). Selection still used validation only, and the choice was frozen before test scoring. But we had already seen the 2026 outcomes from the original run, so **this is a supplementary experiment, not a fresh, untouched test.** We report it because it uses more recent data, and we report the original result above so nothing is hidden.

The two runs agree, which is reassuring:

| Run | Primary | Test MAE | Baseline MAE | Reduction | 95% CI for gain (bps) | Success? |
|---|---|---:|---:|---:|---|---|
| Original (frozen, scored once) | MLP [14] | 30.4872 | 32.8897 | 7.30% | [−0.2553, +5.4667] | No |
| Retrained (supplementary) | MLP [14] | 30.5628 | 32.8897 | 7.08% | [−0.6592, +5.6406] | No |

### 4.2 Evaluation method

All methods are scored on the same 209 target dates. For uncertainty we use a **paired moving-block bootstrap**: we compute the daily error difference between two methods, resample contiguous blocks of 20 sessions (because volatility errors are strongly autocorrelated, and an ordinary bootstrap would make the intervals look too narrow), repeat 2,000 times with seed 441, and take the 2.5th and 97.5th percentiles. Only one comparison counts toward the success claim: the primary against `baseline_mean5`. Every other interval is descriptive and isn't corrected for multiple comparisons.

### 4.3 Main results

All numbers in bps. Lower MAE/RMSE is better; positive bias means overprediction.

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

**Primary result.** MLP [14] reduced test MAE from 32.89 to 30.56 bps, a gain of 2.33 bps (7.08%). That clears the 5% bar, but the 95% interval for the gain is [−0.66, +5.64] bps, which includes zero. **So the success criterion is not met.** The point estimate favors the model, but we can't rule out, at the 95% level, that the gain on this period is zero or even slightly negative.

![Test MAE gain over the 5-day mean for every method, with 95% block-bootstrap intervals](report_figures/test_gain_intervals.png)

*Figure 1. Gain over `baseline_mean5` on the 2026 test set for every method, with 95% paired block-bootstrap intervals. The red line is the validation-selected primary.*

Some other things we see in the table and Figure 1:

- **Every learned model beat the baseline on point estimate** (all 12 have positive gains), but only one interval sits fully above zero: XGBoost [13], with an 8.17% reduction and gain interval [+0.29, +5.22] bps. We treat this as an **exploratory** finding. XGBoost [13] was not the validation pick, it was one of many comparisons, and nothing was corrected for multiplicity. Switching our "main model" to it after seeing the test results would be exactly the kind of cherry-picking our protocol was designed to prevent.
- XGBoost [14] has the lowest test MAE overall (30.17), but its own interval against the baseline still crosses zero. Lowest error and statistically significant are not the same thing.
- **Against HAR:** MLP [14] beat plain HAR by 2.61 bps (interval [+0.40, +5.32]) and HAR-VIX by 2.96 bps ([+1.62, +4.30]), both intervals above zero. Against HAR-log, the strongest classical reference, the gain was 1.14 bps with interval [−0.85, +3.54], so not distinguishable. HAR-log on its own was only 3.6% better than the 5-day mean on test.
- **Persistence is clearly bad.** Using only today's range was 8.18 bps worse than the 5-day mean, with an interval far from zero. A single day is too noisy; you need at least a little averaging.
- **Negative bias is expected.** Most learned models under-predict on average. That's what you'd expect from MAE-optimal (median-targeting) models on a right-skewed target, since the median sits below the mean. HAR-log shows the same pattern (−6.26). The models that add VIX linearly (`har_vix`, `baseline_vix_implied`) over-predict by about 10 to 11 bps on this calm test period.

### 4.4 Do the extra features help?

This was the original question, so we looked at it directly with the nested feature sets.

| Family | Val MAE 7 → 13 → 14 | Test gain 7→13 (bps) | Test gain 13→14 (bps) |
|---|---|---:|---:|
| Ridge | 36.34 → 33.20 → 32.01 | +0.84 | −0.84 |
| SVR | 35.03 → 33.14 → 32.01 | +1.45 | −0.35 |
| XGBoost | 36.01 → 34.11 → 32.03 | +1.36 | +0.03 |
| MLP | 35.26 → 32.70 → 31.67 | +1.19 | −0.07 |

On validation, both feature groups helped every family, and by a fair amount. On the 2026 test, adding the six technical/volume indicators still helped all four families on point estimate (about 0.8 to 1.5 bps), but **all eight paired intervals (four 7→13 and four 13→14) include zero.** Adding VIX did basically nothing on test: it slightly hurt three families and helped XGBoost by 0.03 bps.

So the honest answer is that the indicators look useful in the 2024–2025 validation period and point the right way in 2026, but we can't claim a reliable gain from them, and the VIX gain we saw earlier didn't show up in 2026. That doesn't prove the features are useless; the test period is short and calm, which leaves little room for any feature to show its value.

### 4.5 When does the model help?

![Daily actual range vs. MLP [14] and baseline forecasts over the 2026 test period](report_figures/test_timeseries.png)

*Figure 2. Actual next-day range (gray) with the baseline (blue) and MLP [14] (red) forecasts, January 2 to October 30, 2026.*

| 2026 period | Sessions | Baseline MAE | MLP [14] MAE | Reduction |
|---|---:|---:|---:|---:|
| Q1 | 61 | 37.35 | 33.97 | 9.05% |
| Q2 | 62 | 40.12 | 35.24 | 12.16% |
| Q3 | 64 | 23.12 | 23.49 | −1.60% |
| October (partial Q4) | 22 | 28.58 | 28.52 | 0.20% |

The gain is entirely concentrated in the first half of the year, which was more volatile. In the quiet third quarter the model was slightly worse than the 5-day average, and in October they were about even. Figure 2 shows why: after a spike (look at early June) the 5-day mean jumps up and then stays high for a week, overpredicting the calm days that follow, while the model comes back down faster. In a calm stretch with no spikes there isn't much for the model to correct.

That matches the regime breakdown we did on the original run (these groupings were chosen after the fact, so take them as exploratory). Splitting days by their 5-day mean range into the training period's terciles, the average gain on **high-volatility days stayed about the same** between 2022–2025 and 2026 (9.62 vs. 9.78 bps). What changed is the mix: low-volatility days went from 24.95% of sessions to 43.06%, and on those days the model has basically no edge. Average realized range also dropped from 124.79 to 95.32 bps. This is a big part of why a 12.5% development gain shrank to about 7% in 2026.

Even overall, the model's absolute error was smaller than the baseline's on only 108 of 209 days (51.7%). The gain comes mostly from fewer big misses after volatility spikes, not from being a little better every day. And neither method can see shocks coming: on June 9, 2026 the actual range was 330.9 bps, the model said 100.5 and the baseline said 107.3.

### 4.6 Conclusions

1. **The model points the right way but doesn't pass our bar.** In both the original frozen run and the retrained run, MLP [14] cut MAE by about 7% versus the 5-day mean, more than the 5% target. But in both cases the 95% interval includes zero, so by the criterion we set in the proposal, this is not a success. We'd rather report that plainly than move the goalposts.
2. **Most of the value shows up on volatile days.** The model helps mainly by reacting faster after spikes. When the market is calm, a 5-day average is about as good.
3. **The model family barely matters here.** All four [14] models were within 0.36 bps of each other on validation, and on test every one of the 12 learned models landed between 30.17 and 31.81 bps. XGBoost [13] showed the only interval above zero, but that is exploratory and would need confirming on new data.
4. **Indicators and VIX: promising, not proven.** They clearly helped in validation. On the 2026 test none of the eight feature-group comparisons was significant, and VIX added essentially nothing.
5. **Classical baselines are hard to beat.** HAR-log, a three-variable log regression, came within about 1.1 bps of our best-selected model on test. If we had only compared against persistence (which our model beats by over 10 bps), our results would have looked far more impressive than they really are.

### 4.7 Limitations and what we'd do next

- The test period is only 209 days, about ten months, and most of it was calm. That makes it hard to detect a gain of 2 to 3 bps.
- We reused the 2026 test set in the retrained experiment after seeing the original results. Selection was still validation-only, but this run is supplementary. Checking whether XGBoost [13]'s advantage holds would require data from November 2026 onward that no one has looked at.
- The models are trained once on a fixed window. A real tool would retrain on a rolling or expanding window as new data comes in.
- We forecast a single number. For a user, a prediction interval ("80% chance the range is between X and Y") would arguably be more useful than a point forecast. Quantile regression or conformal prediction would be a natural next step.
- We used daily data only. Intraday data or overnight futures moves might carry information about the next session that daily closes miss, but we haven't tested that.

### 4.8 Reproducibility

The handoff package includes the processed data for all three splits, the 12 trained models, the full 876-row tuning log, every test prediction, and a script (`reproduce.py`) that checks file hashes, reloads all 12 models and regenerates the test predictions and the primary interval. The maximum difference between the saved and regenerated test predictions was 0.0 bps. The training environment was Python 3.13 with versions pinned in `requirements-lock.txt`. For the original frozen run, 27 automated tests (including look-ahead, missing-session and missing-VIX checks) passed before the 2026 data was collected. The two figures in this report are produced by `report_figures/make_figures.py` from the package's result files.

---

## Group Contributions

- **Mingru (Andy) Zhu:** project setup and data collection pipeline (SPY and VIX downloads, feature construction, data protocol); 2026 test-data collection with the frozen preparation and one-time scoring; the retrained train/validation/test experiment and its handoff package; slides.
- **[Name] (GitHub `flashfire1001`):** model training pipeline for Ridge, RBF SVR, XGBoost and MLP; hyperparameter search; saving and reloading models; training diagnostics.
- **Jianrui (Jerry) Zhang:** evaluation framework (metrics, paired moving-block bootstrap, data and prediction integrity checks, comparison tables); simple baselines and the HAR, HAR-log, HAR-VIX and VIX-implied reference models; code review of the training and evaluation branches; this report.

## Acknowledgements

SPY prices are from Yahoo Finance and VIX data from Cboe. The HAR model follows Corsi (2009), "A Simple Approximate Long-Memory Model of Realized Volatility." We used AI assistants for coding and for drafting this report.
