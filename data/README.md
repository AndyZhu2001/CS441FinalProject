# Data Directory

This directory contains the engineered feature tables, data protocol, feature construction scripts, historical raw data, and the frozen 2026 holdout dataset.

| Path | Description |
| :--- | :--- |
| [`features_7.csv`](features_7.csv) | Historical dataset (2005–2025) with 7 volatility-history features |
| [`features_13.csv`](features_13.csv) | Historical dataset (2005–2025) with 7 history + 6 technical indicator features |
| [`features_14.csv`](features_14.csv) | Historical dataset (2005–2025) with all 13 features + Cboe VIX close |
| [`protocol.json`](protocol.json) | Feature-set definitions, split boundaries, and target specification |
| [`part_b_handoff.md`](part_b_handoff.md) | Notes on the historical feature tables and split conventions |
| [`features.py`](features.py) | Causal feature computation from daily SPY OHLCV + VIX |
| [`prepare_final.py`](prepare_final.py) | Frozen 2026 collection, NYSE calendar check, and feature-reproduction script |
| [`final_history/`](final_history/) | Raw historical SPY and VIX CSVs through 2025 (used for feature reproduction checks) |
| [`final_2026/`](final_2026/) | Raw 2026 downloads with SHA-256 receipts, manifest, and processed 2026 feature CSVs |
