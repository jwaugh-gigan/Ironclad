# Operations Manual

Ironclad has three main workflows:

1. Validate configuration and environment.
2. Build research data, train a model, and approve it.
3. Run paper-trading sessions, reconcile Alpaca, and generate daily reports.

## Install

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Edit `.env` with Alpaca paper credentials. V1 intentionally refuses non-paper trading.

Required Alpaca paper values:

```text
APCA_API_KEY_ID=...
APCA_API_SECRET_KEY=...
APCA_API_BASE_URL=https://paper-api.alpaca.markets
IRONCLAD_ENV=paper
```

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

The default paper profile now uses the first 101 symbols from the S&P universe file and fully-invested sizing:

```yaml
universe:
  mode: sp500
  max_symbols: 101

position_sizing:
  mode: fully_invested
```

If you change universe size, rerun data fetch, feature build, training, backtest, and model approval before trading.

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

`data fetch`, `features build`, and `train` print timestamped progress lines while running. Progress is written to stderr, and the final command result remains JSON on stdout.

For Linux NVIDIA GPU training with TensorFlow's CUDA pip wheels, source the local GPU environment helper before running TensorFlow commands:

```bash
. scripts/tensorflow_gpu_env.sh
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
ironclad train --profile single_gpu
```

`single_gpu` requires TensorFlow to see a GPU. If the GPU check prints an empty list, fix the CUDA runtime path before training or use `--profile macbook` for CPU training.

`ironclad features build` reads the stored daily and hourly bars, creates one training row per hourly decision point, uses only prior completed daily bars for daily context, adds the next-close-return label, and writes:

```text
data/parquet/features/part-000.parquet
```

`ironclad train` reads feature Parquet, imports `models.default_ranker`, trains a TensorFlow/Keras model, writes a model artifact, writes metadata, and registers the run in SQLite:

```text
models/registry/RUN_ID/model.keras
models/registry/RUN_ID/metadata.json
```

If `train` reports `no_feature_data`, run `ironclad features build` first.

Read `docs/MODEL_AUTHORING.md` for raw bar examples, feature rows, label semantics, and the model module contract.

## Backtest And Approval

```bash
ironclad backtest --model RUN_ID
ironclad model approve RUN_ID
```

`ironclad backtest` replays the stored feature Parquet through the saved model, scores each hourly decision point, applies the same buy ranking, risk engine, sell rules, and same-day sell block used by paper trading, then evaluates the configured gate. It writes the pass/fail result back to SQLite. `ironclad model approve` refuses runs that did not pass this replay gate.

Backtest `risk_blocks` are normal risk-engine blocks, such as cash reserve or daily buy limits. `rule_violations` means the replay saw invalid data or an impossible state and will fail approval.

`ironclad model approve` marks a passing model as tradable in SQLite. Trading commands block order submission when no model is approved.

## Daily Manual Routine

Before market hours, check state:

```bash
ironclad trade status --config configs/bot.yaml
```

Start an hourly observation session:

```bash
ironclad trade session start --config configs/bot.yaml --dry-run
```

Start an hourly paper-order execution session only after reviewing a dry run:

```bash
ironclad trade session start --config configs/bot.yaml --execute
```

The session runs one pass every `trading.scan_interval_minutes`. Each pass fetches recent daily/hourly Alpaca bars, builds one latest feature row per symbol, scores the approved model, evaluates risk, and submits paper orders only with `--execute`.

Execution mode is part of the audit trail:

- `--dry-run` means observe and audit decisions without submitting Alpaca orders.
- `--execute` explicitly allows Alpaca paper order submission.
- If neither flag is passed, the command follows `trading.dry_run_default`, currently `true`.
- `--dry-run` and `--execute` are mutually exclusive.
- Any API, service wrapper, or UI that starts execution should present an explicit execute confirmation before calling the non-dry-run path.
- The prompt record should include operator/request id, requested mode, phase, approved run id, decision time when known, and any reason text so the daily report can explain the pass.

Stop the normal daily session with Ctrl+C. Do not use `trade stop` for normal shutdown because it enables the kill switch.

After market close, generate the report:

```bash
ironclad report daily --config configs/bot.yaml --date YYYY-MM-DD
```

The report command reconciles Alpaca account, orders, fills, and positions into SQLite, then writes:

```text
reports/YYYY-MM-DD.md
reports/YYYY-MM-DD.csv
```

Daily reports include decision audit/outcome rows when they have been recorded, plus derived metrics:

- Overall and top-k hit rate from decision outcomes.
- Turnover from filled notional divided by ending equity.
- Slippage in basis points from decision outcomes or proposal/fill price pairs.
- Max drawdown from account equity snapshots.
- Per-symbol signal, order, fill, outcome, blocked, slippage, and P&L aggregates.
- Blocked counts by reason and symbol.

## One-Off Runs

Dry-run once:

```bash
ironclad trade once --config configs/bot.yaml --phase all --dry-run
```

`trade once` runs one trading pass. It fetches recent Alpaca daily/hourly bars for the configured universe, builds one inference row per symbol, scores the approved model, and evaluates risk controls. With `--dry-run`, it prints the predictions and would-submit orders but does not submit Alpaca orders. Use `--phase buy`, `--phase sell`, or `--phase all`.

Submit one paper-trading pass only after the dry-run output looks right:

```bash
ironclad trade once --config configs/bot.yaml --phase all --execute
```

For API-driven one-off execution, require the same explicit execute prompt described above before mapping the request to non-dry-run execution.

V1 is still paper-only and refuses non-paper Alpaca credentials. If `trading.regular_hours_only` is true, non-dry-run trading blocks outside regular US market hours.

Start the legacy scheduled service:

```bash
ironclad trade start --config configs/bot.yaml --dry-run
```

`trade start` runs the same loop as `trade session start`, but `trade session start` is the recommended manual daily command.

Emergency stop:

```bash
ironclad trade stop --config configs/bot.yaml
```

`trade stop` enables the SQLite kill switch and attempts to cancel open unfilled orders if Alpaca is available. It does not liquidate positions by default. Creating `var/KILL_SWITCH` also blocks all new orders.

To trade again after an emergency stop, clear the kill switch in SQLite or remove `var/KILL_SWITCH` if that file was used.

## Demo Command

```bash
ironclad demo modules
```

The demo command exercises the module APIs with local fakes and temporary state. It is useful for seeing config loading, state, risk decisions, feature generation, universe filtering, and backtest gate behavior without placing orders.

## State

SQLite stores operational state at `state.database_path` in `configs/bot.yaml`.

Use it for order audit history, positions, risk decisions, durable decision audit/outcome rows, kill-switch state, and approved model records. Do not store large feature matrices there.

Parquet stores research data under `data.parquet_root`:

```text
data/parquet/bars/
data/parquet/features/
```

This split keeps live operational state transactional and keeps large training datasets efficient to scan.

## Risk And Scaling

Risk controls are configured in `configs/bot.yaml` and are evaluated before any paper order can be submitted. The current controls include long-only trading, denylist, maximum open positions, daily buy limits, single-position exposure, gross exposure, cash reserve, minimum price, minimum average dollar volume, stop loss, take profit, trailing stop, and max hold days.

Universe scale is controlled by `universe.mode` and `universe.max_symbols`:

- `watchlist`: fastest debug path.
- `sp500`: local S&P file in `configs/universes/sp500.yaml`; current default uses 101 symbols.
- `full_market`: Alpaca asset-driven mode for future hardening.

Large historical datasets, features, and model inputs stay in Parquet. Operational audit state stays in SQLite.

## More References

- `docs/API.md` lists every command, option, output shape, and side effect.
- `docs/REPORTING.md` explains report fields, accounting source of truth, and diagrams.
- `docs/MODEL_AUTHORING.md` explains feature rows, model modules, and training metadata.
- `docs/TESTING.md` explains local tests and safe API audit prompts.
