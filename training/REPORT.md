# Part B Deliverables Report: Training, Model Selection, and Evaluation

> **Final-evaluation update (2026-12-06):** The unchanged primary MLP [14]
> achieved a 7.30% MAE reduction on 209 independent 2026 target sessions.
> Its 95% MAE-difference interval was [-5.4667, +0.2553] bps, so the formal
> success criterion was **not met**. See the [final report](../results/final_2026/REPORT.md).
> The development results below are supplementary: 2022-2025 was inspected
> during the pilot, although this training pipeline uses validation for
> selection. Statements below about exceeding the success target refer only
> to development-stage numerical results, not formal final acceptance.
> Final VIX-increment intervals all cross zero; the earlier mechanism
> explanations should be treated as hypotheses, not established findings.

**Project:** Predicting SPY's Next-Day Intraday Price Range Using Machine Learning (CS 441 Final Project)  
**Scope:** Part B — Model Training, Hyperparameter Selection, Model Persistence, and Integration with Part C Evaluation  
**Branch:** `part-b` (branched off `origin/jerry/baselines-har` to reuse Part C's validated baselines, HAR references, and evaluation pipeline)

---

## 1. Executive Summary

We trained and selected **12 machine learning models** spanning **4 model families** (`ridge`, `svr_rbf`, `xgboost`, `mlp`) across **3 nested feature sets** (`7`, `13`, `14`) strictly adhering to Part A's `protocol.json` and Part C's `evaluation/rules.json`.

### Headline Findings (Ready for Presentation)

1. **Success Criterion Exceeded by 2.5×–3.6× on Both Splits:**
   * The project success target is **$\ge 5\%$ lower MAE** than the validation-selected baseline (`baseline_mean5`: **46.52 bps** on validation, **42.71 bps** on development) with a 95% moving-block bootstrap confidence interval strictly below `0`.
   * Our **frozen primary model** — **`mlp [14]`** (selected strictly by lowest validation MAE) — achieves:
     * **Validation (2019–2021):** **38.14 bps** (**-18.0%** vs `baseline_mean5`; diff `-8.38 bps`, 95% CI `[-11.48, -5.55]`).
     * **Development (2022–2025, untouched during tuning):** **37.39 bps** (**-12.5%** vs `baseline_mean5`; diff `-5.32 bps`, 95% CI `[-8.46, -2.93]`).
   * All four model families with feature set `14` achieve **14.2%–18.0%** MAE reduction on validation and **12.2%–13.4%** on untouched development, all with 95% block-bootstrap CIs strictly below zero.
2. **Decisive Improvement Over Classical Econometric Benchmarks (HAR):**
   * On validation, `mlp [14]` (**38.14 bps**) beats the strongest HAR benchmark (`har_log`: **43.34 bps**) by **5.20 bps (-12.0%)**.
   * On development, all four `[14]` models (**36.99–37.50 bps**) beat both `har_vix` (**39.73 bps**) and `har_log` (**40.45 bps**) by **2.23–2.74 bps**.
3. **Statistically Significant Feature-Set Progression (`7 → 13 → 14`):**
   * **Technical + volume indicators (`13` vs `7`):** Statistically significant MAE reduction across **all 4 model families on both splits** (8/8 paired bootstrap CIs strictly `< 0`, reducing MAE by **4.3%–6.9%**).
   * **Cboe VIX (`14` vs `13`):** Statistically significant further MAE reduction for **all 3 nonlinear models (`mlp`, `svr_rbf`, `xgboost`) on both splits** (6/6 paired CIs strictly `< 0`, reducing MAE by another **2.1%–4.3%**).
4. **Regime Robustness Across All 7 Years (2019–2025):**
   * Every `[14]` ML model outperforms `baseline_mean5`, `har_log`, and `har_vix` in **every single calendar year** from 2019 through 2025 — including the March 2020 COVID-19 crash (`mlp [14]`: **56.08 bps** vs `baseline_mean5` **69.40 bps** and `har_vix` **68.54 bps**), the 2022 inflation/rate bear market, and the 2025 volatility shock.

---

## 2. Data Protocol & Anti-Leakage Discipline

All experiments strictly follow `data/protocol.json` and `evaluation/rules.json`:

| Split | Target Date Window | Samples | Role in Part B |
| --- | --- | ---: | --- |
| `train` | 2005-04-01 to 2018-12-31 | 3,462 | Sole split used to fit all scalers, target statistics, and model weights |
| `validation` | 2019-01-03 to 2021-12-31 | 756 | Sole split used for hyperparameter selection, early stopping, and primary model selection (by MAE) |
| `development` | 2022-01-04 to 2025-12-31 | 1,002 | Held completely untouched during training/tuning; used only for post-selection out-of-sample checks |
| `final` | 2026-01-01 to 2026-10-30 | — | Unseen holdout; `training/train.py` explicitly aborts if `final` rows are present |

**Feature Sets (Nested):**
* **`7` (Historical SPY volatility):** `range_1`, `range_mean_5`, `return_std_5`, `range_mean_20`, `return_std_20`, `range_mean_60`, `return_std_60`
* **`13` (+ SPY technical & volume indicators):** `7` + `atr14`, `bbwidth20`, `rsi14`, `macd_hist`, `volume_ratio`, `volume_zscore`
* **`14` (+ Implied volatility):** `13` + `vix_close`

**Target:** `target_bps` $= 10{,}000 \times \ln(\text{High}_{t+1} / \text{Low}_{t+1}) \ge 0$. All feature values are strictly observed at the close of `feature_date` $t$, with zero missing values across all 5,220 rows.

---

## 3. Training Methodology & Modeling Rationale

### 3.1 Statistical Diagnosis of the Training Data
Exploratory inspection of `train` (`N = 3,462`, `d ≤ 14`) revealed four structural properties that directly guided our model design:
1. **Heavy right-skew and regime tails:** `target_bps` has skewness **3.82** (median `94.2` bps, mean `124.0` bps, 99th percentile `566.3` bps, max `1,193.3` bps during the 2008 crisis). All volatility features (`range_*`, `return_std_*`, `atr14`, `bbwidth20`, `vix_close`) share skewness **2.5–3.8**.
2. **Strong multicollinearity:** The volatility proxies correlate heavily with one another (`r = 0.63–0.78` with `target_bps`), requiring regularization.
3. **Asymmetric leverage effect:** `rsi14` correlates **`-0.55`** with `log(target_bps)` — selloffs (low RSI) drive disproportionately larger next-day ranges than rallies.
4. **Small effective sample size:** Because volatility clusters over ~20-day regimes, 3,462 daily rows correspond to ~150–200 independent market regimes. High-capacity unregularized models easily overfit daily noise.

### 3.2 Preprocessing, Target Transforms, and MAE Alignment
* **Feature transform (`raw` vs `log_pos`):** In `log_pos` mode (`training/data.py`), strictly positive right-skewed volatility/ratio features (`range_*`, `return_std_*`, `atr14`, `bbwidth20`, `volume_ratio`, `vix_close`) are log-transformed via $\ln(\max(x, 10^{-8}))$ before train-only `StandardScaler`, while signed/bounded indicators (`rsi14`, `macd_hist`, `volume_zscore`) are only standardized.
* **Target transform & L1/MAE alignment:** Minimizing squared error (MSE) on raw heavy-tailed `target_bps` over-weights extreme crisis days and targets the conditional **mean**, whereas our primary metric is **MAE**, whose Bayes-optimal predictor is the conditional **median**. Accordingly, each model family compares raw L1/MAE objectives against log-target modeling (`exp(pred)` naturally estimates the conditional median and guarantees strictly positive forecasts).
* **Nonnegativity guarantee:** Every model wrapper clips outputs at `>= 0.0` bps.
* **Why MAE-optimal models have negative bias (`-3` to `-17 bps`):** Because `target_bps` is right-skewed (`mean ≈ 124` bps vs `median ≈ 94` bps), predicting the conditional median systematically sits below the conditional mean. Notice `har_log` exhibits the exact same negative bias (`-10.69` bps on validation, `-10.57` bps on development). This is mathematically expected under MAE, not a calibration bug.

### 3.3 Model Families & Why We Kept All Four
To honor the proposal (`Ridge`, `XGBoost`, `MLP`) while accounting for small-sample tabular realities, we kept all three proposed families and added **RBF SVR** as a fourth distinct nonlinear family (kernel method):

| Model Family | Mathematical Motivation for This Dataset | Tuned Hyperparameter Space (Selected on `validation` MAE) |
| --- | --- | --- |
| **`ridge`** | L2-regularized linear baseline across all 7/13/14 features; generalizes `har` / `har_log` while controlling multicollinearity. | `feature_mode ∈ {raw, log_pos}`, `log_target ∈ {False, True}`, `alpha ∈ [0.1, ..., 1000]` (32 trials) |
| **`svr_rbf`** | Smooth nonlinear Gaussian kernel + $\epsilon$-insensitive L1 loss (naturally aligned with MAE and outlier-resistant); convex, deterministic, and fast at `N = 3,462`. Target standardized on `train` for fast libsvm convergence. | `feature_mode ∈ {raw, log_pos}`, `log_target ∈ {True, False}`, `C ∈ [0.1..10]`, `gamma ∈ {scale, 0.01, 0.03, 0.1}`, `epsilon ∈ {0.02, 0.08}` (160 trials) |
| **`xgboost`** | Captures feature interactions (e.g., RSI × VIX × recent range); regularized with shallow trees (`max_depth ≤ 4`, high `min_child_weight`, subsampling, L1/L2 penalties) + validation early stopping (`patience=40`). | `target_mode ∈ {raw_l1, log_l1, log_l2}`, `max_depth ∈ {2, 3, 4}`, `min_child_weight ∈ {15, 40}`, `reg_lambda ∈ {2, 10}`, `reg_alpha ∈ {0, 1}`, `lr=0.03` (72 trials) |
| **`mlp`** | Small PyTorch neural net (`SiLU`, `Dropout=0.15`, `AdamW`, gradient clipping, early stopping on exact validation bps MAE). Stabilized via **5-seed ensembling** (`seeds 441–445`) to eliminate seed variance; compares standard vs linear-skip residual architecture. | `feature_mode ∈ {log_pos, raw}`, `target_mode ∈ {log_l1, log_l2, raw_l1}`, `hidden_dims ∈ {(32,), (64,32)}`, `weight_decay ∈ {1e-3, 1e-2}`, `residual_linear ∈ {True, False}` (28 trials × 5 seeds) |

### 3.4 Training Dynamics & Hyperparameter Diagnostics

To verify clean optimization and guard against overfitting, [`training/diagnostics.py`](diagnostics.py) traces epoch-by-epoch and boosting-round learning curves alongside hyperparameter sensitivity:

![Training and Validation Learning Curves for MLP [14] and XGBoost [14]](../results/figures/training_curves.png)

* **MLP `[14]` (5-seed ensemble, left):** Validation MAE drops rapidly from ~46 bps to ~39 bps within the first 10 epochs and reaches its optimum around epochs 10–29 (mean epoch 24), where early stopping halts training before validation MAE drifts upward past epoch 35 as train MAE continues falling toward 36.5 bps.
* **XGBoost `[14]` (log-L2, `max_depth=3`, right):** Train and validation MAE descend smoothly through ~120 trees and reach minimum validation error at **round 172**, after which additional trees continue fitting training noise while validation MAE flattens and creeps up.

![Hyperparameter Sensitivity and Generalization Gap](../results/figures/hyperparam_sensitivity.png)

* **Ridge `[14]` (left):** Predicting `log(y)` outperforms raw `y` by 3–10 bps across every regularization strength `alpha`.
* **RBF SVR `[14]` (middle):** A smooth kernel (`gamma=0.01`) with moderate regularization (`C=1.0`, MAE `38.94 bps`) dominates, whereas overly flexible kernels (`gamma=0.1, C=10.0`) overfit severely (`51.67 bps`).
* **Generalization check (right):** All four `[14]` models show tight Train / Validation / Development consistency, achieving `36.99–37.50 bps` on untouched `development` (2022–2025).

---

## 4. Selected Hyperparameters (All 12 Models)

Full audit trails are saved in `results/tables/part_b_selection.csv`, `results/tables/part_b_tuning_log.csv`, and `training/artifacts/manifest.json`.

| Model | Feature Set | Selected Preprocessing & Hyperparameters | Train MAE | Val MAE | Dev MAE |
| --- | :---: | --- | ---: | ---: | ---: |
| **`mlp`** *(Primary)* | **`14`** | `log_pos`, `raw_l1`, `hidden=[64,32]`, `dropout=0.15`, `wd=1e-3`, `skip=False`, 5-seed avg | 37.38 | **38.14** | 37.39 |
| `svr_rbf` | `14` | `log_pos`, `log_target=False` (std y), `C=1.0`, `gamma=0.01`, `epsilon=0.02` | 37.32 | 38.94 | 37.50 |
| `ridge` | `14` | `raw`, `log_target=True`, `alpha=3.0` | 39.76 | 39.06 | 37.34 |
| `mlp` | `13` | `log_pos`, `raw_l1`, `hidden=[64,32]`, `dropout=0.15`, `wd=1e-3`, `skip=False`, 5-seed avg | 37.94 | 39.08 | 38.20 |
| `xgboost` | `14` | `log_l2`, `max_depth=3`, `min_child_weight=15`, `lambda=2`, `alpha=1`, `lr=0.03` | 36.04 | 39.93 | **36.99** |
| `svr_rbf` | `13` | `log_pos`, `log_target=False` (std y), `C=1.0`, `gamma=0.01`, `epsilon=0.02` | 37.86 | 40.29 | 38.53 |
| `ridge` | `13` | `log_pos`, `log_target=True`, `alpha=300.0` | 38.56 | 40.80 | 38.38 |
| `xgboost` | `13` | `raw_l1`, `max_depth=3`, `min_child_weight=15`, `lambda=2`, `alpha=0`, `lr=0.03` | 35.58 | 41.31 | 38.65 |
| `mlp` | `7` | `log_pos`, `log_l1`, `hidden=[64,32]`, `dropout=0.15`, `wd=1e-2`, `skip=False`, 5-seed avg | 40.33 | 41.96 | 40.35 |
| `svr_rbf` | `7` | `log_pos`, `log_target=True`, `C=3.0`, `gamma=0.01`, `epsilon=0.08` | 40.11 | 42.78 | 40.36 |
| `xgboost` | `7` | `log_l2`, `max_depth=2`, `min_child_weight=15`, `lambda=2`, `alpha=0`, `lr=0.03` | 39.92 | 43.64 | 40.38 |
| `ridge` | `7` | `log_pos`, `log_target=True`, `alpha=0.1` | 40.73 | 43.83 | 40.44 |

**Notable Selection Patterns:**
* Every winning `mlp` and `svr_rbf` configuration chose **`log_pos`** feature transformation, confirming that compressing right-skewed volatility features improves generalization across market regimes.
* `svr_rbf` consistently preferred a very smooth kernel (`gamma=0.01`), avoiding overfitting to daily noise.
* `ridge [13]` selected strong L2 shrinkage (`alpha=300.0`) to stabilize the 13 collinear SPY features, whereas adding `vix_close` (`ridge [14]`) reduced optimal shrinkage to `alpha=3.0`.
* `xgboost` consistently selected shallow trees (`max_depth=2–3`) and achieved the lowest MAE (`36.99 bps`) and RMSE (`56.71 bps`) on the untouched `development` split.

---

## 5. Complete Evaluation & Block-Bootstrap Results (Part C Pipeline)

All metrics below were generated directly by `python -m evaluation.evaluate` (2,000-replicate paired moving-block bootstrap, `block_length=20`, 95% percentile CI, `seed=441`) after passing all 15 integrity checks in `evaluation/checks.py`.

### 5.1 Main Model Comparison vs. `baseline_mean5`

![MAE by Model and Feature Set on Validation and Development](../results/figures/mae_by_model.png)

#### Validation Split (2019–2021, `n = 756`)

| Model | Feature Set | MAE (bps) | RMSE (bps) | Bias (bps) | MAE Diff vs Baseline | 95% Block-Bootstrap CI | Rel. MAE Impr. | Sig. (`CI < 0`) |
| --- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| **`mlp` *(Primary)*** | **`14`** | **38.14** | **59.97** | -6.55 | **-8.38** | **[-11.48, -5.55]** | **+18.0%** | **Yes** |
| `svr_rbf` | `14` | 38.94 | 60.84 | -5.76 | -7.58 | [-10.07, -4.92] | +16.3% | Yes |
| `ridge` | `14` | 39.06 | 63.13 | -9.14 | -7.46 | [-10.00, -4.82] | +16.0% | Yes |
| `mlp` | `13` | 39.08 | 62.53 | -11.16 | -7.44 | [-10.17, -4.92] | +16.0% | Yes |
| `xgboost` | `14` | 39.93 | 60.84 | -3.04 | -6.59 | [-8.67, -4.41] | +14.2% | Yes |
| `svr_rbf` | `13` | 40.29 | 63.56 | -11.17 | -6.23 | [-8.65, -3.83] | +13.4% | Yes |
| `ridge` | `13` | 40.80 | 65.44 | -10.66 | -5.72 | [-7.76, -3.72] | +12.3% | Yes |
| `xgboost` | `13` | 41.31 | 64.30 | -10.30 | -5.21 | [-7.27, -3.06] | +11.2% | Yes |
| `mlp` | `7` | 41.96 | 66.87 | -11.24 | -4.57 | [-6.37, -2.72] | +9.8% | Yes |
| `svr_rbf` | `7` | 42.78 | 68.54 | -11.25 | -3.75 | [-5.28, -1.84] | +8.1% | Yes |
| `har_log` *(Ref)* | `none` | 43.34 | 70.12 | -10.69 | -3.18 | [-5.29, -0.62] | +6.8% | Yes |
| `xgboost` | `7` | 43.64 | 69.02 | -9.30 | -2.88 | [-4.70, -0.54] | +6.2% | Yes |
| `ridge` | `7` | 43.83 | 71.89 | -11.46 | -2.69 | [-5.10, +0.67] | +5.8% | No |
| `har` *(Ref)* | `none` | 44.01 | 66.02 | +1.20 | -2.51 | [-4.13, -0.87] | +5.4% | Yes |
| `har_vix` *(Ref)* | `none` | 45.87 | 63.12 | +15.45 | -0.65 | [-3.77, +2.56] | +1.4% | No |
| **`baseline_mean5`** | `none` | **46.52** | 70.12 | +0.65 | 0.00 | — | 0.0% | — |

#### Development Split (2022–2025, `n = 1,002` — Untouched Out-of-Sample)

| Model | Feature Set | MAE (bps) | RMSE (bps) | Bias (bps) | MAE Diff vs Baseline | 95% Block-Bootstrap CI | Rel. MAE Impr. | Sig. (`CI < 0`) |
| --- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| **`xgboost`** | **`14`** | **36.99** | **56.71** | -9.15 | **-5.71** | **[-9.09, -3.37]** | **+13.4%** | **Yes** |
| `ridge` | `14` | 37.34 | 57.65 | -17.46 | -5.36 | [-8.98, -2.67] | +12.6% | Yes |
| **`mlp` *(Primary)*** | **`14`** | **37.39** | 58.28 | -12.27 | **-5.32** | **[-8.46, -2.93]** | **+12.5%** | **Yes** |
| `svr_rbf` | `14` | 37.50 | 59.33 | -11.93 | -5.21 | [-7.92, -3.12] | +12.2% | Yes |
| `mlp` | `13` | 38.20 | 59.88 | -11.74 | -4.50 | [-7.49, -2.21] | +10.5% | Yes |
| `ridge` | `13` | 38.38 | 60.52 | -8.09 | -4.33 | [-6.84, -2.37] | +10.1% | Yes |
| `svr_rbf` | `13` | 38.53 | 60.66 | -10.83 | -4.18 | [-6.78, -2.15] | +9.8% | Yes |
| `xgboost` | `13` | 38.65 | 60.78 | -10.64 | -4.06 | [-6.36, -2.14] | +9.5% | Yes |
| `har_vix` *(Ref)* | `none` | 39.73 | 58.29 | +2.45 | -2.97 | [-5.78, -0.75] | +7.0% | Yes |
| `mlp` | `7` | 40.35 | 63.89 | -12.54 | -2.35 | [-4.22, -0.78] | +5.5% | Yes |
| `svr_rbf` | `7` | 40.36 | 64.26 | -12.96 | -2.34 | [-4.22, -0.82] | +5.5% | Yes |
| `xgboost` | `7` | 40.38 | 64.26 | -10.86 | -2.32 | [-4.29, -0.83] | +5.4% | Yes |
| `ridge` | `7` | 40.44 | 64.84 | -10.81 | -2.27 | [-4.26, -0.72] | +5.3% | Yes |
| `har_log` *(Ref)* | `none` | 40.45 | 64.71 | -10.57 | -2.25 | [-4.18, -0.69] | +5.3% | Yes |
| **`baseline_mean5`** | `none` | **42.71** | 66.96 | +0.04 | 0.00 | — | 0.0% | — |

### 5.2 Feature-Set Ablation Tests (`13 vs 7` and `14 vs 13`)

![Feature-Set Progression Across 7, 13, and 14 Features](../results/figures/feature_ablation.png)

| Split | Comparison | Model | MAE Diff (bps) | 95% Block-Bootstrap CI | Rel. Impr. | Stat. Sig. (`CI < 0`) |
| --- | :---: | --- | ---: | :---: | ---: | :---: |
| Validation | `13` vs `7` | `mlp` | -2.88 | [-5.62, -1.07] | +6.9% | **Yes** |
| Validation | `13` vs `7` | `ridge` | -3.03 | [-5.99, -1.12] | +6.9% | **Yes** |
| Validation | `13` vs `7` | `svr_rbf` | -2.49 | [-5.17, -0.35] | +5.8% | **Yes** |
| Validation | `13` vs `7` | `xgboost` | -2.32 | [-4.83, -0.68] | +5.3% | **Yes** |
| Development | `13` vs `7` | `mlp` | -2.15 | [-3.64, -0.82] | +5.3% | **Yes** |
| Development | `13` vs `7` | `ridge` | -2.06 | [-3.11, -0.98] | +5.1% | **Yes** |
| Development | `13` vs `7` | `svr_rbf` | -1.83 | [-3.06, -0.64] | +4.5% | **Yes** |
| Development | `13` vs `7` | `xgboost` | -1.74 | [-2.88, -0.55] | +4.3% | **Yes** |
| Validation | `14` vs `13` | `mlp` | -0.94 | [-1.61, -0.22] | +2.4% | **Yes** |
| Validation | `14` vs `13` | `svr_rbf` | -1.35 | [-2.03, -0.44] | +3.3% | **Yes** |
| Validation | `14` vs `13` | `xgboost` | -1.39 | [-2.65, -0.10] | +3.4% | **Yes** |
| Validation | `14` vs `13` | `ridge` | -1.74 | [-4.11, +0.19] | +4.3% | No |
| Development | `14` vs `13` | `mlp` | -0.82 | [-1.30, -0.34] | +2.1% | **Yes** |
| Development | `14` vs `13` | `svr_rbf` | -1.03 | [-1.60, -0.48] | +2.7% | **Yes** |
| Development | `14` vs `13` | `xgboost` | -1.66 | [-3.23, -0.49] | +4.3% | **Yes** |
| Development | `14` vs `13` | `ridge` | -1.04 | [-2.61, +0.29] | +2.7% | No |

**Key Analytical Insight for the Presentation:**  
Adding `vix_close` (`14` vs `13`) yields **tight, statistically significant gains for all three nonlinear models (`mlp`, `svr_rbf`, `xgboost`)**, whereas linear models (`ridge` and `har_vix`) have wider CIs crossing zero because a purely linear VIX term can overreact during sudden VIX spikes (e.g., March 2020, where `har_vix` incurred `+15.45 bps` bias). Nonlinear models dampen extreme VIX spikes and extract forward-looking volatility information cleanly.

### 5.3 Regime Robustness: Year-by-Year MAE (bps)

![MAE by Calendar Year Subperiod (2019–2025)](../results/figures/mae_by_period.png)

| Model | 2019 (Val) | 2020 COVID (Val) | 2021 (Val) | 2022 Bear (Dev) | 2023 (Dev) | 2024 (Dev) | 2025 Shock (Dev) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_mean5` | 30.95 | 69.40 | 39.06 | 57.96 | 33.88 | 33.19 | 45.87 |
| `har_log` | 29.10 | 65.59 | 35.20 | 56.67 | 32.18 | 31.06 | 41.98 |
| `har_vix` | 29.08 | 68.54 | 39.85 | 54.19 | 31.55 | 32.10 | 41.15 |
| `ridge [14]` | 27.70 | 57.51 | 31.86 | 52.76 | 31.45 | 28.82 | **36.40** |
| `svr_rbf [14]` | **26.92** | 58.47 | 31.32 | 52.52 | 30.57 | 28.50 | 38.48 |
| `xgboost [14]` | 27.69 | 59.21 | 32.76 | **52.39** | **30.18** | **28.46** | 37.01 |
| **`mlp [14]` *(Primary)*** | 27.18 | **56.08** | **31.05** | 53.33 | 30.49 | 28.61 | 37.17 |

Every `[14]` ML model beats both `baseline_mean5` and `har_log` in **7 out of 7 calendar years**.

### 5.4 Forecast Trajectory & Residual Diagnostics (`mlp [14]`)

![Forecast Trajectory and Residual Diagnostics for mlp [14]](../results/figures/predictions_diagnostics.png)

* **Faster regime reaction (top panels):** During both the March 2020 COVID crash and the April 2025 volatility shock, `baseline_mean5` lags after sudden spikes and overshoots during cool-downs, whereas `mlp [14]` adapts faster and avoids prolonged post-spike over-prediction.
* **Residual distribution (bottom right):** `mlp [14]` concentrates error tightly around `0` with much less positive overshoot (`+30` to `+100 bps`) than `baseline_mean5`; the negative mean bias (`-12.3 bps`) comes from the rare left tail of unpredictable extreme shock days, confirming median-aligned MAE behavior.

---

## 6. Methodological Nuance & Honest Limitations (Great for Q&A)

1. **Why `mlp [14]` won Validation while `xgboost [14]` edged ahead on Development:**
   * All four `[14]` models sit within a remarkably tight **0.51 bps band** on untouched development (`36.99` to `37.50` bps — statistically indistinguishable).
   * Because `mlp` and `xgboost` use early stopping on `validation` while `ridge` and `svr_rbf` do not, `mlp`'s validation advantage (`38.14` vs `38.94–39.93`) reflects both genuine COVID-2020 robustness (`56.08` bps) and mild validation selection optimism.
   * Per `evaluation/rules.json`, we **freeze `mlp [14]`** as our single pre-registered primary model for the formal 2026 success claim (selected strictly on `validation` without peeking at `development` or `final`), while preserving all 12 saved models for full descriptive comparison on 2026.
2. **Static Train Window (2005–2018) vs. Rolling Retraining:**
   * All models were trained strictly on 2005–2018 to honor the fixed-split protocol (`protocol.json`). In live production, periodic expanding-window retraining would adapt to structural market shifts (e.g., 0DTE options growth post-2022).

---

## 7. Deliverables Inventory & Part C Handoff Guide

### Delivered Files
* **Code & Tests:**
  * [`training/data.py`](data.py) — Protocol-checked loader & leak-free `FeaturePreprocessor`
  * [`training/models.py`](models.py) — Uniform wrappers (`RidgeModel`, `SVRModel`, `XGBoostModel`, `MLPModel`)
  * [`training/train.py`](train.py) — Full 12-configuration training, selection, saving, and prediction export
  * [`training/predict.py`](predict.py) — Standalone inference CLI for frozen artifacts
  * [`training/diagnostics.py`](diagnostics.py) — Learning-curve, hyperparameter-sensitivity, and forecast-diagnostic plotter
  * [`training/tests/test_training.py`](tests/test_training.py) — 5 unit tests (anti-leakage, nonnegativity, save/load round-trip, unseen `final` split inference)
  * [`requirements.txt`](../requirements.txt) — Reproducible Python dependency spec
* **Saved Artifacts & Outputs:**
  * [`training/artifacts/manifest.json`](artifacts/manifest.json) + 12 artifact folders (`ridge_{7,13,14}`, `svr_rbf_{7,13,14}`, `xgboost_{7,13,14}`, `mlp_{7,13,14}`)
  * [`results/predictions/models.csv`](../results/predictions/models.csv) (62,640 rows — verified against `predict.py` to `3.57e-05` bps and passed all 15 Part C checks)
  * [`results/tables/part_b_selection.csv`](../results/tables/part_b_selection.csv), [`results/tables/part_b_tuning_log.csv`](../results/tables/part_b_tuning_log.csv), [`results/tables/training_loss_history.csv`](../results/tables/training_loss_history.csv)
  * Updated Part C outputs: [`results/tables/comparison.csv`](../results/tables/comparison.csv), [`results/tables/paired_intervals.csv`](../results/tables/paired_intervals.csv), [`results/tables/subperiods.csv`](../results/tables/subperiods.csv), [`results/figures/mae_by_model.png`](../results/figures/mae_by_model.png), [`results/figures/mae_by_period.png`](../results/figures/mae_by_period.png)
  * Part B diagnostic figures: [`results/figures/training_curves.png`](../results/figures/training_curves.png), [`results/figures/hyperparam_sensitivity.png`](../results/figures/hyperparam_sensitivity.png), [`results/figures/feature_ablation.png`](../results/figures/feature_ablation.png), [`results/figures/predictions_diagnostics.png`](../results/figures/predictions_diagnostics.png)

### Verification Status
* `python -m unittest discover -s evaluation/tests -t .` — **12/12 PASSED**
* `python -m unittest discover -s training/tests -t .` — **5/5 PASSED**
* `python -m evaluation.evaluate` — **15/15 integrity checks PASSED**
* `training.predict` round-trip check — **PASSED** (`max_abs_diff = 3.57e-05 bps` across 62,640 rows)

### How Part C Runs the One-Time 2026 Final Test Scoring
Once Part A delivers the 2026 feature CSVs (`features_7.csv`, `features_13.csv`, `features_14.csv` with `split == "final"`):

```sh
# Generate 2026 predictions for all 12 frozen Part B models (no retraining!)
python -m training.predict \
  --features-dir <path_to_2026_data> \
  --splits final \
  --out results/predictions/final_models.csv

# Or score only the pre-registered primary model (mlp [14])
python -m training.predict \
  --features-dir <path_to_2026_data> \
  --splits final \
  --primary-only \
  --out results/predictions/final_primary.csv
```

No hyperparameters, scalers, or weights need to be touched for final evaluation.
