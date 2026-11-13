# CS 441 Final Project

本项目用 SPY 日频数据和 VIX 收盘值预测 SPY 下一交易日的日内价格区间。预测标签为 `target_bps`，单位为对数区间基点。

## 项目目录

| 路径 | 用途 |
| --- | --- |
| `part_b_handoff.zip` | Part A 交接说明、三组特征 CSV 和数据协议 |
| [`data/`](data/) | 解压后的开发数据 |
| [`training/`](training/) | Part B 训练代码与模型配置 |
| [`evaluation/`](evaluation/) | 基线比较、指标计算和最终测试代码 |
| [`results/`](results/) | 模型预测、指标表和图表 |

## 开始训练

在仓库根目录执行：

```sh
unzip -n part_b_handoff.zip -d data
```

1. 阅读 `data/part_b_handoff.md`。
2. 按 `data/protocol.json` 选择特征列。
3. 用 `train` 拟合预处理和模型。
4. 用 `validation` 选择模型和超参数。
5. 用 `development` 做补充评估。

| 切分 | 样本数 |
| --- | ---: |
| `train` | 3,462 |
| `validation` | 756 |
| `development` | 1,002 |

2026 年 1 月 1 日至 10 月 30 日留作独立最终测试期。
