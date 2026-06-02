# Backtesting

V1 backtesting is designed around hourly replay because live trading scans hourly.

The approval gate checks:

- positive out-of-sample return
- Sharpe above the configured threshold
- max drawdown below the configured cap
- minimum trade count
- zero trading-rule violations

Model approval is a two-step process:

1. Train and backtest the model.
2. Approve a passing run with `ironclad model approve RUN_ID`.

The current implementation includes the gate and model registry plumbing. Historical replay expansion should keep using the same risk engine and same no-same-day-sell rule used by live paper trading.

## Command Behavior

```bash
ironclad backtest --model RUN_ID
```

The backtest command should evaluate the model against historical replay metrics. The gate currently checks the configured metric thresholds:

```yaml
backtest:
  min_trades: 20
  min_sharpe: 0.25
  max_drawdown_pct: 20
  require_positive_return: true
```

The intended replay loop is:

1. Load historical feature rows.
2. Score each hourly decision point.
3. Rank symbols.
4. Apply the same risk engine used by live paper trading.
5. Simulate market/day fills.
6. Block same-day sells.
7. Compute P&L, Sharpe, drawdown, trade count, and rule violations.

The model should not be approved until the replay metrics pass the gate.
