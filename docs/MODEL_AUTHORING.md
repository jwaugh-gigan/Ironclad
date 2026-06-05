# Model Authoring

The default model lives in `models/default_ranker.py`.

Custom model modules should expose:

```python
def build_model(input_shape, config):
    ...
```

The model should output one score per row. V1 interprets that score as predicted return to the next trading-day close and ranks symbols from highest to lowest.

Keep feature schema changes paired with feature metadata and backtests. A model should not be approved until the backtest gate passes.

## Current Feature Schema

`ironclad features build` writes rows to:

```text
data/parquet/features/part-000.parquet
```

Each row is one hourly decision point for one symbol. Example:

```json
{
  "symbol": "AAPL",
  "timestamp": "2026-01-02T15:00:00+00:00",
  "hour": 15,
  "hour_sin": -0.7071,
  "hour_cos": -0.7071,
  "open": 100.25,
  "high": 101.10,
  "low": 99.80,
  "close": 100.90,
  "volume": 1250000,
  "hour_return": 0.00898,
  "close_to_open_return": 0.00648,
  "hour_range_pct": 0.01303,
  "hour_close_position": 0.84615,
  "volume_change_1h": 0.12,
  "daily_open": 98.50,
  "daily_high": 101.50,
  "daily_low": 98.20,
  "daily_close": 99.75,
  "daily_volume": 84500000,
  "daily_return": 0.0047,
  "daily_range_pct": 0.0336,
  "daily_close_position": 0.4697,
  "daily_volume_change": -0.08,
  "close_vs_daily_close": 0.0115,
  "label_next_close_return": 0.02180
}
```

The trainer currently uses numeric columns except:

- `symbol`
- `timestamp`
- `label_next_close_return`

For the example row, the TensorFlow input vector is:

```text
[hour, hour_sin, hour_cos, open, high, low, close, volume, hour_return, ...]
```

The supervised target is:

```text
0.02180
```

That target means the next trading-day close was about `2.18%` above the current hourly close.

The default ranker includes a Keras `Normalization` layer named `feature_normalization`. The trainer adapts that layer on the training split before fitting, so the saved `.keras` artifact accepts raw feature values at inference time.

## Raw Bar To Training Row

Alpaca bars are first stored as raw observations:

```json
{
  "symbol": "AAPL",
  "timestamp": "2026-01-02T15:00:00+00:00",
  "open": 100.25,
  "high": 101.10,
  "low": 99.80,
  "close": 100.90,
  "volume": 1250000,
  "timeframe": "1Hour"
}
```

Feature generation combines hourly context with the prior completed daily bar and computes the target:

```text
label_next_close_return = next_daily_close / current_hourly_close - 1
```

If `current_hourly_close` is `100.90` and `next_daily_close` is `103.10`, then:

```text
103.10 / 100.90 - 1 = 0.02180
```

## Changing The Model

Keep the function name stable:

```python
def build_model(input_shape, config):
    ...
```

You can change layers, activations, regularization, optimizer, or metrics inside that function. If you add or remove feature columns, also update the feature builder and rerun:

```bash
ironclad features build --profile single_gpu
ironclad train --profile single_gpu
```
