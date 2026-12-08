# 最新重训成果包 · 2026-12-08

**[下载完整成果包（约 6.3 MB）](https://github.com/AndyZhu2001/CS441FinalProject/raw/refs/heads/retrained-team-handoff-2026-12-08/handoffs/2026-12-08/CS441_Team_Handoff_2026-12-08.zip)**

- [中文交接说明](handoffs/2026-12-08/README.md)
- [可直接转发给队友的消息](handoffs/2026-12-08/TEAM_UPDATE.txt)
- [最新英文实验报告](handoffs/2026-12-08/REPORT_EN.md)

本次完整重跑了 876 组候选配置。
数据仅分为 Training、Validation 和 Test。

| 数据集 | 目标日期范围 | 样本数 |
|---|---|---:|
| Training | 2005–2023 | 4,720 |
| Validation | 2024–2025 | 502 |
| Test | 2026-01-02 至 2026-10-30 | 209 |

Validation 选出的主模型仍为 MLP［14］。
新主模型测试 MAE 为 30.5628 bps，基线为 32.8897 bps。
误差下降 7.08%，但改善区间仍包含零。
XGBoost［13］的优势属于未校正的探索性比较。
2026 年结果此前已查看，本次应报告为补充实验。

压缩包包含处理后的数据、12 个模型、结果表、复核脚本和最新 PPT。
请使用压缩包中的文件复现最新实验。
本目录下原有源码和结果保持不变，仍对应原实验。
原分支 `final-2026-evaluation` 保留在原位置。
本分支仅新增交接文件和此下载入口。

压缩包 SHA-256：`b734e6c6472b3f0611dbb8307ed5c046fd3bd4860af9c4b3bdc34a307326660e`。

---

## 原项目说明（保留）

# CS 441 Final Project

This project uses daily SPY data and VIX closing values to predict SPY's intraday price range for the next trading session. The target, `target_bps`, is the next session's log high-to-low range in basis points.

## Repository layout

| Path | Purpose |
| --- | --- |
| `part_b_handoff.zip` | Part A handoff notes, three feature CSVs, and the data protocol |
| [`data/`](data/) | Extracted development data |
| [`training/`](training/) | Part B training code and model configurations |
| [`evaluation/`](evaluation/) | Baseline comparisons, metrics, and final evaluation code |
| [`results/`](results/) | Predictions, metric tables, and figures |

## Getting started

Run this command from the repository root.

```sh
unzip -n part_b_handoff.zip -d data
```

1. Read `data/part_b_handoff.md`.
2. Select input columns using `data/protocol.json`.
3. Fit preprocessing and models on `train`.
4. Select models and hyperparameters on `validation`.
5. Use `development` for supplementary evaluation.

| Split | Samples |
| --- | ---: |
| `train` | 3,462 |
| `validation` | 756 |
| `development` | 1,002 |

The independent final test period runs from January 1 through October 30, 2026.

The frozen final-data preparation and one-time scoring procedure are in
[`evaluation/FINAL_README.md`](evaluation/FINAL_README.md). This uses the existing
MLP [14] primary and validation-selected baseline without retraining.

## Final holdout outcome

The 2026 holdout contains **209 sessions**, with no missing-input exclusions.
The unchanged MLP [14] achieved **30.4872 bps MAE**, versus **32.8897 bps** for
baseline_mean5: a **7.30%** reduction. The paired 95% interval for the MAE
difference is **[-5.4667, +0.2553] bps**. Because it includes zero, the
prespecified joint success criterion was **not met**.

See the [final results report](results/final_2026/REPORT.md),
[machine-readable decision](results/final_2026/summary.json), and
[data provenance](data/final_2026/manifest.json). No final ranking was used to
replace the primary model. The 2022-2025 results remain development evidence.
