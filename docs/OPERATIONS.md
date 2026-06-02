# Operations Manual

Ironclad has three main workflows:

1. Validate configuration and environment.
2. Build research data, train a model, and approve it.
3. Run paper-trading commands with a kill switch.

## Install

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Edit `.env` with Alpaca paper credentials. V1 intentionally refuses non-paper trading.

On Linux NVIDIA GPU systems, install TensorFlow's CUDA pip wheels too:

```bash
pip install -e ".[dev,gpu]"
```

## Validate Setup

```bash
ironclad config validate --config configs/bot.yaml
ironclad universe validate --config configs/bot.yaml
ironclad trade status --config configs/bot.yaml
```

`ironclad config validate` loads the YAML config and checks required sections such as `environment`, `state`, `universe`, `risk`, and `model`. It should pass before any data or trading command.

`ironclad universe validate` resolves the configured universe without placing orders. In `watchlist` mode it reads `universe.watchlist`; in `sp500` mode it reads `configs/universes/sp500.yaml`; full-market validation requires Alpaca asset access.

`ironclad trade status` opens the SQLite state database and reports kill-switch state, open position count, and the currently approved model if one exists.

For Alpaca Basic market data, keep `data.feed: iex` in `configs/bot.yaml`. Recent SIP data requires a paid data subscription.

## Research Flow

The training flow has three separate steps:

```bash
ironclad data fetch --profile single_gpu
ironclad features build --profile single_gpu
ironclad train --profile single_gpu
```

`ironclad data fetch` pulls Alpaca historical stock bars for the configured universe and hardware profile. It writes raw bar Parquet files:

```text
data/parquet/bars/timeframe=1Day/part-000.parquet
data/parquet/bars/timeframe=1Hour/part-000.parquet
```

The profile controls data size. For example, `single_gpu` allows more symbols, more history, a larger batch size, and more epochs than `macbook`.

For Linux NVIDIA GPU training with TensorFlow's CUDA pip wheels, source the local GPU environment helper before running TensorFlow commands:

```bash
. scripts/tensorflow_gpu_env.sh
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
ironclad train --profile single_gpu
```

`single_gpu` requires TensorFlow to see a GPU. If the GPU check prints an empty list, fix the CUDA runtime path before training or use `--profile macbook` for CPU training.

`ironclad features build` reads the stored daily and hourly bars, creates one training row per hourly decision point, adds the next-close-return label, and writes:

```text
data/parquet/features/part-000.parquet
```

`ironclad train` reads feature Parquet, imports `models.default_ranker`, trains a TensorFlow/Keras model, writes a model artifact, writes metadata, and registers the run in SQLite:

```text
models/registry/RUN_ID/model.keras
models/registry/RUN_ID/metadata.json
```

If `train` reports `no_feature_data`, run `ironclad features build` first.

## Example Raw Bar

Raw bars are market observations from Alpaca. A daily or hourly bar has this shape:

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

Bars are not model inputs by themselves. They are stored so feature generation and backtests can be replayed later.

## Example Training Row

Feature generation converts bars into TensorFlow-ready rows:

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

During training, `symbol`, `timestamp`, and `label_next_close_return` are not feature inputs. The numeric model input vector is:

```text
[hour, hour_sin, hour_cos, open, high, low, close, volume, hour_return, ...]
```

The target value is `label_next_close_return`. The default model stores feature normalization inside the `.keras` artifact, learns to predict that value, and the bot ranks symbols by the predicted score.

## Backtest And Approval

```bash
ironclad backtest --model RUN_ID
ironclad model approve RUN_ID
```

`ironclad backtest` evaluates whether a model meets the configured approval gate. The current implementation includes the gate plumbing and metrics checks; the replay backtester should be expanded as the trading loop matures.

`ironclad model approve` marks a passing model as tradable in SQLite. Trading commands block order submission when no model is approved.

## Start And Stop

Dry-run once:

```bash
ironclad trade once --config configs/bot.yaml --phase all --dry-run
```

`trade once` runs one trading pass. With `--dry-run`, it checks readiness and safety gates but does not submit Alpaca orders. Use `--phase buy`, `--phase sell`, or `--phase all`.

Start the scheduled service:

```bash
ironclad trade start --config configs/bot.yaml --dry-run
```

`trade start` runs the scheduled service loop using `trading.scan_interval_minutes`. Keep `--dry-run` while validating data, model approval, and risk behavior.

Stop trading:

```bash
ironclad trade stop --config configs/bot.yaml
```

`trade stop` enables the SQLite kill switch and attempts to cancel open unfilled orders if Alpaca is available. It does not liquidate positions by default. Creating `var/KILL_SWITCH` also blocks all new orders.

## Demo Command

```bash
ironclad demo modules
```

The demo command exercises the module APIs with local fakes and temporary state. It is useful for seeing config loading, state, risk decisions, feature generation, universe filtering, and backtest gate behavior without placing orders.

## State

SQLite stores operational state at `state.database_path` in `configs/bot.yaml`.

Use it for order audit history, positions, risk decisions, kill-switch state, and approved model records. Do not store large feature matrices there.

Parquet stores research data under `data.parquet_root`:

```text
data/parquet/bars/
data/parquet/features/
```

This split keeps live operational state transactional and keeps large training datasets efficient to scan.
