# Historical context for the 2026 holdout

These are the original Part A snapshots, copied without modification.
Their SHA-256 values must equal `data/protocol.json` before preparation.

- `spy_daily_through_2025.csv`: Yahoo Finance daily SPY quote OHLCV,
  2005-01-03 through 2025-12-31. Source API:
  `https://query1.finance.yahoo.com/v8/finance/chart/SPY?period1=1104537600&period2=1767225600&interval=1d`.
  Quote OHLC is used, not `adjclose`. Cash dividend gaps remain in return and
  ATR inputs, as in the original pilot.
- `vix_through_2025.csv`: original Cboe daily VIX snapshot used by Part A.
  Source: `https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv`.

The complete SPY history initializes the exponentially weighted ATR, RSI and
MACD calculations. Truncating context to 60 observations would change those
features. `data/features.py` preserves the original formulas exactly.
`check_historical_reproduction` compares every uploaded historical feature
value against recomputation before any final outcomes are collected.

The original snapshots did not record a retrieval timestamp. Their existing
Part A hashes provide identity, not proof of the original collection time.
New 2026 downloads record HTTP URLs, retrieval times, byte counts and hashes.
