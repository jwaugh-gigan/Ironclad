# Testing

The included tests use Python's standard-library `unittest` so the repository can be checked before optional dependencies are installed.

Run:

```bash
PYTHONPATH=src:. python3 -m unittest discover -s tests
```

Focused reporting checks:

```bash
PYTHONPATH=src:. python3 -m unittest tests.test_reporting
```

These cover daily report rendering, Alpaca reconciliation fakes, durable decision/outcome rows, hit rate, top-k metrics, turnover, drawdown, slippage, per-symbol metrics, and blocked-count CSV rows.

After installing dev dependencies, pytest can also discover the same tests:

```bash
pytest
```

Optional dependencies are still required for real Alpaca, TensorFlow, Pandas, and PyArrow workflows.

After fetching real Alpaca bars, build features with:

```bash
ironclad features build --profile single_gpu
```

## Safe API Audit Prompt

Use this prompt when asking an agent to validate the repo without placing or canceling real Alpaca orders:

```text
Audit Ironclad's CLI/API surface end to end without submitting, canceling, or modifying real Alpaca orders. Do not use real Alpaca clients for non-dry trading paths.

Use a temporary config derived from configs/bot.yaml with state.database_path, data.parquet_root, reports.root, and model.registry_path under a temp directory. Use fake Alpaca market/trading adapters and monkeypatch TradingRuntime.from_config where needed.

For every command in docs/API.md and build_parser(), verify parser help, accepted options, invalid choices, default dry-run behavior, --dry-run/--execute mutual exclusion, dispatch exit code, stdout shape, and temp-only side effects. For trade once/start/session, assert --dry-run never calls submit_market_order and --execute only records calls on a fake adapter.

Report docs/parser/config mismatches, Alpaca contact points, SQLite mutations, and any command that can submit or cancel paper orders.
```
