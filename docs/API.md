# Ironclad Command API

All commands accept the global environment option:

```bash
ironclad --env-file .env COMMAND
```

`--env-file` defaults to `.env`. Commands that create Alpaca clients require paper credentials and refuse live trading configuration.

## Config

```bash
ironclad --env-file .env config validate --config configs/bot.yaml
```

- Purpose: validate required config sections and paper-only environment.
- Options: `--config`, default `configs/bot.yaml`.
- Contacts Alpaca: no.
- Mutates SQLite: no.
- Can submit paper orders: no.
- Output: JSON with `status`, `config_path`, and the loaded `config`.

## Universe

```bash
ironclad --env-file .env universe validate --config configs/bot.yaml --universe watchlist
```

- Purpose: show the resolved universe without placing orders.
- Options:
  - `--config`, default `configs/bot.yaml`.
  - `--universe watchlist|sp500|full_market`, default from config.
- Contacts Alpaca: no for `watchlist` and `sp500`; `full_market` requires future remote validation.
- Mutates SQLite: no.
- Can submit paper orders: no.
- Output: JSON with `count`, the full resolved `symbols` list, and the effective `config` after any `--universe` override.

## Data Fetch

```bash
ironclad --env-file .env data fetch --config configs/bot.yaml --profile macbook
```

- Purpose: fetch historical Alpaca bars and write Parquet research data.
- Options:
  - `--config`, default `configs/bot.yaml`.
  - `--profile macbook|single_gpu|dgx`, default `macbook`.
- Contacts Alpaca: yes, stock market data; full-market universe also needs trading assets.
- Mutates SQLite: no.
- Writes files: `data/parquet/bars/...`.
- Can submit paper orders: no.
- Progress: timestamped status lines on stderr while resolving the universe, fetching daily/hourly bars, and writing Parquet.
- Output: JSON with `status`, symbol count, bar counts, and output paths. Blocked requests return JSON with `status: blocked` and `reason`.

## Feature Build

```bash
ironclad --env-file .env features build --config configs/bot.yaml --profile macbook
```

- Purpose: convert daily/hourly bars into labeled model feature rows.
- Options:
  - `--config`, default `configs/bot.yaml`.
  - `--profile macbook|single_gpu|dgx`, default `macbook`.
- Contacts Alpaca: no.
- Mutates SQLite: no.
- Writes files: `data/parquet/features/part-000.parquet`.
- Can submit paper orders: no.
- Progress: timestamped status lines on stderr while reading bars, building rows by symbol, checking labels, and writing Parquet.
- Output: JSON with `status`, input bar counts, feature row count, feature path, and profile.

## Train

```bash
ironclad --env-file .env train --config configs/bot.yaml --profile macbook
```

- Purpose: train the configured Keras model and register a model run.
- Options:
  - `--config`, default `configs/bot.yaml`.
  - `--profile macbook|single_gpu|dgx`, default `macbook`.
- Contacts Alpaca: no.
- Mutates SQLite: yes, inserts or updates `model_runs`.
- Writes files: `models/registry/RUN_ID/model.keras` and `metadata.json`.
- Can submit paper orders: no.
- Progress: timestamped status lines on stderr for dependency/GPU checks, feature loading, data split, model setup, each epoch, evaluation, artifact writes, and SQLite registration.
- Output: JSON with `status`, `run_id`, artifact paths, profile, and metrics. If feature data is missing, output has `status: no_feature_data`.

## Backtest

```bash
ironclad --env-file .env backtest --config configs/bot.yaml --model RUN_ID
```

- Purpose: replay stored feature rows through a saved model and evaluate the approval gate.
- Options:
  - `--config`, default `configs/bot.yaml`.
  - `--model RUN_ID`, optional; default latest registered model.
- Contacts Alpaca: no.
- Mutates SQLite: yes, updates the model run with gate metrics and pass/fail status.
- Can submit paper orders: no.
- Output: JSON with `passed`, `reasons`, and `metrics`. Replay metrics include `risk_blocks` and `risk_blocks_by_reason` for normal risk-engine blocks. `rule_violations` is reserved for invalid replay inputs or impossible states and will fail the gate.

## Model Approve

```bash
ironclad --env-file .env model approve RUN_ID --config configs/bot.yaml
```

- Purpose: mark one gate-passing model as tradable.
- Options:
  - positional `RUN_ID`.
  - `--config`, default `configs/bot.yaml`.
- Contacts Alpaca: no.
- Mutates SQLite: yes, clears previous approvals and approves the selected model.
- Can submit paper orders: no.
- Output: plain text, `approved model: RUN_ID`. Failed approval errors say whether the run is missing, failed the backtest gate, or is blocked by stale approval metadata.

## Trade Status

```bash
ironclad --env-file .env trade status --config configs/bot.yaml
```

- Purpose: show kill switch state, open position count, and approved model.
- Options: `--config`, default `configs/bot.yaml`.
- Contacts Alpaca: no.
- Mutates SQLite: may create/migrate schema when opening the database.
- Can submit paper orders: no.
- Output: JSON with `database_path`, `kill_switch`, `kill_switch_reason`, `open_positions`, and `approved_model`.

## Trade Once

```bash
ironclad --env-file .env trade once --config configs/bot.yaml --phase all --dry-run
```

- Purpose: run one model decision pass using recent Alpaca daily/hourly bars.
- Options:
  - `--config`, default `configs/bot.yaml`.
  - `--phase buy|sell|all`, default `all`.
  - `--dry-run`, forces observation mode.
  - `--execute`, explicitly allows Alpaca paper order submission.
  - If neither flag is passed, the default is `trading.dry_run_default`, currently `true`.
- Contacts Alpaca: yes, market data; trading account/positions when available.
- Mutates SQLite: yes, records predictions, durable decision audit rows, risk decisions, reconciled account/order/fill/position data, and submitted order records. Filled positions come from Alpaca reconciliation only.
- Can submit paper orders: yes, only with `--execute` when gates pass.
- Output: JSON. Blocked output includes `status: blocked`, `reason`, and `phase`. Successful output includes `status`, `phase`, `approved_model`, `decision_time`, `warnings`, `predictions`, and optional `buy_orders`/`sell_orders`.

Execution mode audit rule:

- CLI dry run: pass `--dry-run`.
- CLI execute: pass `--execute`.
- `--dry-run` and `--execute` are mutually exclusive.
- API/UI wrappers should expose an explicit `execute` confirmation before calling the non-dry-run path. The prompt should state the requested `phase`, approved `run_id`, `decision_time`, and that execute mode may submit Alpaca paper orders.
- Store the prompt answer, operator/request id, requested mode (`dry_run` or `execute`), and any reason text in the decision audit/outcome context so reports can explain why the pass was observed or executed.

## Trade Start

```bash
ironclad --env-file .env trade start --config configs/bot.yaml --dry-run
```

- Purpose: run the trading loop repeatedly using `trading.scan_interval_minutes`.
- Options:
  - `--config`, default `configs/bot.yaml`.
  - `--dry-run`, forces observation mode.
  - `--execute`, explicitly allows Alpaca paper order submission.
  - If neither flag is passed, the default is `trading.dry_run_default`, currently `true`.
- Contacts Alpaca: same as repeated `trade once`.
- Mutates SQLite: same as repeated `trade once`.
- Can submit paper orders: yes, only with `--execute` when gates pass.
- Output: prints one result per loop pass.

## Trade Session Start

```bash
ironclad --env-file .env trade session start --config configs/bot.yaml --dry-run
```

- Purpose: recommended manual hourly session command for daily operation.
- Options:
  - `--config`, default `configs/bot.yaml`.
  - `--dry-run`, forces observation mode.
  - `--execute`, explicitly allows Alpaca paper order submission.
  - If neither flag is passed, the default is `trading.dry_run_default`, currently `true`.
- Contacts Alpaca: same as repeated `trade once`.
- Mutates SQLite: same as repeated `trade once`.
- Can submit paper orders: yes, only with `--execute` when gates pass.
- Output: prints one result per loop pass. Stop normal daily sessions with Ctrl+C.

## Trade Stop

```bash
ironclad --env-file .env trade stop --config configs/bot.yaml
```

- Purpose: emergency stop. Enables the kill switch and attempts to cancel open Alpaca orders.
- Options: `--config`, default `configs/bot.yaml`.
- Contacts Alpaca: yes, if the trading adapter is available.
- Mutates SQLite: yes, sets kill switch flags.
- Can submit paper orders: no, but can cancel open orders.
- Output: JSON with `kill_switch`, `canceled_open_orders`, and `cancel_error`.

## Report Daily

```bash
ironclad --env-file .env report daily --config configs/bot.yaml --date YYYY-MM-DD
```

- Purpose: reconcile Alpaca account/orders/positions/fills and write readable daily reports.
- Options:
  - `--config`, default `configs/bot.yaml`.
  - `--date YYYY-MM-DD`, required.
- Contacts Alpaca: yes when credentials are available; reports still render local audit data if an adapter cannot be created.
- Mutates SQLite: yes, records account snapshots, reconciled order statuses, fill summaries, and Alpaca-synced positions.
- Writes files: `reports/YYYY-MM-DD.md` and `reports/YYYY-MM-DD.csv` when enabled in config.
- Can submit paper orders: no.
- Output: JSON with `status`, `date`, `outputs`, `reconciliation`, and `counts`.

Report row types, metrics, and review workflow are documented in `docs/REPORTING.md`.

## Demo

```bash
ironclad --env-file .env demo modules
```

- Purpose: exercise core modules with local fakes.
- Options: none.
- Contacts Alpaca: no.
- Mutates SQLite: only temporary state inside a temporary directory.
- Can submit paper orders: no.
- Output: human-readable module snapshots.
