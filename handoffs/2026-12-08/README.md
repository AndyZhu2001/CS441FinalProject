> [下载完整成果包](https://github.com/AndyZhu2001/CS441FinalProject/raw/refs/heads/retrained-team-handoff-2026-12-08/handoffs/2026-12-08/CS441_Team_Handoff_2026-12-08.zip)。此 GitHub 目录提供压缩包及可在线阅读的说明。下文的文件路径均指解压后的目录。

# CS441 最新实验交接说明

整理日期：2026-12-08。此包对应本次完整重训结果。

## 先看哪些文件

1. 先读本说明。
2. 查看 `slides/CS441_Latest_Report.pptx`。
3. 引用 `results/test_metrics.csv` 中的数值。
4. 用 `python reproduce.py` 复核结果。

## 这次改了什么

这次重新调参并训练了全部模型。
本次使用下面三个数据集。
2022–2023 年的数据现在参与训练。
2024–2025 年的数据现在用于调参。
中间不再留出一个额外实验数据集。

| 数据集 | 目标日期范围 | 样本数 | 用途 |
|---|---|---:|---|
| Training | 2005–2023 | 4,720 | 拟合预处理参数和模型权重 |
| Validation | 2024–2025 | 502 | 选择超参数、早停轮次和主模型 |
| Test | 2026-01-02 至 2026-10-30 | 209 | 评价选定模型 |

CSV 的 `split` 只有 `train`、`validation`、`test`。
数据目录提供处理后的特征和目标值。
原始下载快照继续保留在原仓库。
本次测试只覆盖 2026 年 1–10 月。
请不要把它写成完整的 2026 年测试。

样本按预测目标日期划分。
预测可以使用此前日期的历史信息。
原始价格从 2005-01-03 开始。
前 60 个交易日用于初始化滚动特征。
第一个有效预测目标日为 2005-04-01。

## 我们预测什么

模型预测 SPY 下一个交易日的最高价与最低价之间的相对幅度。
幅度越大，表示当天价格波动范围越宽。
模型不预测涨跌方向，也不分别预测最高价和最低价。

目标定义：`10000 × ln(下一交易日最高价 / 最低价)`。
目标和误差的单位为 log-range basis points，简称 bps。
输入只包含预测时已经发布的 SPY 和 VIX 信息。
SPY 数据来自 Yahoo Finance。VIX 数据来自 Cboe。

## 模型和训练

五种主要方法包括一个基线和四类学习模型。
基线使用最近五个交易日的平均幅度。
学习模型为 Ridge、RBF SVR、XGBoost 和 MLP。
每类学习模型均有 7、13、14 特征版本。
因此，共保存了 12 个训练后的配置。

- 7 特征：历史价格幅度和收益率波动。
- 13 特征：再加六项技术和成交量指标。
- 14 特征：再加 VIX。

全部 876 组候选配置均已重新运行。
Ridge 共 96 组，SVR 共 480 组。
XGBoost 共 216 组，MLP 共 84 组。
每个 MLP 候选配置平均五个固定随机种子的预测。
参数、网格和种子均保存在 `config/`。

模型权重和预处理参数只用 Training 拟合。
Validation 用于调参和早停。
训练后没有把 Validation 合并回 Training。
选模规则为 Validation MAE 最低。

## 主模型为何仍是 MLP

Validation 选中 MLP 的 14 特征版本。
其 Validation MAE 为 31.6745 bps。
XGBoost 的 13 特征版本为 34.1101 bps。
因此，主模型仍为 MLP［14］。
这是新训练的模型，不是沿用旧权重。

新 MLP 的隐藏层为 64 和 32 个单元。
模型包含线性跳跃连接。
输入使用 Training 拟合的标准化参数。
模型对对数目标使用 L1 损失。
完整设置见 `config/selection.json`。

## 测试结果

所有方法使用相同的 209 个目标日期。
下表为测试 MAE，单位为 bps。越低越好。

| 方法 | 7 特征 MAE | 13 特征 MAE | 14 特征 MAE |
|---|---:|---:|---:|
| 5 日均值基线 | 32.8897 | 同一基线 | 同一基线 |
| Ridge | 31.6709 | 30.8350 | 31.6720 |
| SVR (RBF) | 31.8124 | 30.3581 | 30.7112 |
| XGBoost | 31.5666 | 30.2036 | 30.1703 |
| MLP | 31.6754 | 30.4895 | 30.5628 |

主模型 MLP［14］的 MAE 为 30.5628 bps。
基线 MAE 为 32.8897 bps。
主模型的相对误差下降为 7.08%。
改善幅度为 2.3270 bps。
改善的 95% 区间为 [−0.6592, +5.6406] bps。
区间包含零，主模型未达到显著改善标准。

XGBoost［13］的相对误差下降为 8.17%。
其改善区间为 [+0.2924, +5.2247] bps。
这个区间不包含零，是探索性发现。
它不是 Validation 选出的主模型。
该区间也未做多重比较校正。
不能仅凭这个结果，事后改称它为原先选定的主模型。

XGBoost［14］的测试 MAE 最低，为 30.1703 bps。
但它相对基线的区间仍包含零。
最低误差和统计显著并不是同一个标准。

八项特征组比较的区间均包含零。
当前结果未确立 VIX 或新增六项指标的可靠增益。
这不等于证明这些特征毫无作用。

## 统计口径和结论边界

主指标为 MAE，辅助指标为 RMSE 和 bias。
正 bias 表示预测偏高。
置信区间使用配对移动区块 bootstrap。
区块长度为 20 个交易日。
重复抽样 2,000 次，随机种子为 441。

说明文字中的改善值为：基线 MAE 减去模型 MAE。
CSV 区间中的 `diff` 为：模型 MAE 减去参考模型 MAE。
两种方向相反，转换时要反转端点顺序。

2026 年的原测试结果此前已被查看。
本次选模只使用 Validation。
但本次重训仍应报告为补充实验。
不能把复用的 2026 数据称为全新独立测试。
项目没有运行交易策略或盈利测试。

建议汇报结论：
> MLP［14］由验证集选出。
> 它在测试期降低了误差，但改善未达到统计显著。
> XGBoost［13］显示出探索性优势。
> 后续应在未查看的新数据上验证该发现。

## 文件目录

| 路径 | 内容 |
|---|---|
| `TEAM_UPDATE.txt` | 可直接发到群里的简短说明 |
| `REPORT_EN.md` | 最新实验的英文技术报告 |
| `slides/` | 最新 19 页 PPT，含讲稿备注 |
| `data/features_7.csv` | 三个数据集的 7 特征表 |
| `data/features_13.csv` | 三个数据集的 13 特征表 |
| `data/features_14.csv` | 三个数据集的 14 特征表 |
| `data/protocol.json` | 数据日期、样本数、特征定义和规则 |
| `data/features.py` | 因果特征的计算公式 |
| `models/` | 12 个最新模型及预处理参数 |
| `config/selection.json` | 最终参数和 Validation 选择结果 |
| `config/search_grid.json` | 完整搜索网格 |
| `results/tuning_log.csv` | 全部 876 组候选配置的日志 |
| `results/test_metrics.csv` | 所有模型和参考方法的测试指标 |
| `results/test_paired_intervals.csv` | 模型及特征组比较的置信区间 |
| `results/test_predictions.csv` | 每个测试日的预测值和真实值 |
| `results/model_train_validation.csv` | 12 个模型在训练和验证期的预测 |
| `results/validation_metrics.csv` | 验证期指标 |
| `results/test_quarters.csv` | 各季度的测试指标 |
| `training/`、`evaluation/` | 复核模型所需的代码 |
| `reproduce.py` | 校验、预测复核和可选重训入口 |
| `provenance/` | 原实验的冻结及检查记录 |
| `MANIFEST.json` | 此分享包的文件哈希 |

PPT 正文使用本次三段数据划分。
附录第 15、16、18 页保留旧实验对照。
这些页明确标注为 Original。
它们不是当前实验的额外数据集。
原模型和原结果保留在原项目中，没有混入此包的模型目录。

## 解压后如何复核

只查看报告或 PPT，无需安装 Python 包。
若要复核预测，请使用包内记录的环境。
原训练环境为 Python 3.13.14。
依赖版本见 `requirements-lock.txt`。

在解压目录执行：

```sh
python -m pip install -r requirements-lock.txt
python reproduce.py
```

程序会检查文件哈希和三个数据集。
程序会重新加载 12 个模型并生成测试预测。
程序还会检查参考模型、指标和主模型区间。
过程不下载数据，也不重新调参。
程序不会覆盖保存的结果。

只校验文件时，无需安装科学计算依赖：

```sh
python reproduce.py --files-only
```

如需自行再跑完整调参，请指定新目录：

```sh
python reproduce.py --retune --output ../my_new_run
```

这条命令运行全部 876 组候选配置。
它只用 Training 和 Validation。
它不会用 Test 选择模型。
它不自动生成新的 Test 评价。
完整重训耗时取决于机器环境。
本次原实验的候选配置累计计算约 10.2 分钟。

`provenance/selection_freeze.json` 的路径相对于原仓库。
它记录源实验的冻结状态。
分享包自身的完整性应使用 `MANIFEST.json` 检查。
