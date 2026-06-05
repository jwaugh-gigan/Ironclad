# Reporting

Daily reports are generated after the trading day with:

```bash
ironclad report daily --config configs/bot.yaml --date YYYY-MM-DD
```

The command attempts Alpaca reconciliation first, then writes:

```text
reports/YYYY-MM-DD.md
reports/YYYY-MM-DD.csv
```

## What The Report Means

The Markdown report is meant for daily review. It includes:

- Summary: model run, equity, cash, daily P&L, counts, and reconciliation status.
- What Happened Today: plain-language order, fill, and position summary.
- Needs Attention: missing fills, missing account snapshots, blocked decisions, or skipped reconciliation.
- Report Metrics: hit rate, turnover, drawdown, slippage, and blocked counts.
- Top-K Outcomes: hit rate for outcome rows ranked in the top 1, 3, 5, and 10.
- Per-Symbol Metrics: signal, order, fill, outcome, blocked, slippage, and P&L aggregates by symbol.
- Decision Outcomes: durable follow-up data for audited decisions.
- Model Signals: ranked model scores for each decision time.
- Orders: submitted/reconciled Alpaca order records.
- Fills: aggregate fill summaries from Alpaca order data.
- Open Positions: current Alpaca-synced positions.
- Risk Notes: counts of allowed and blocked risk decisions by reason.

The CSV report is a normalized audit export. Each row has a `row_type` such as `summary`, `prediction`, `decision`, `decision_outcome`, `risk_decision`, `order`, `fill`, `position`, `account_snapshot`, `metric`, `top_k_metric`, `per_symbol_metric`, or `blocked_count`.

## Metrics

Report metrics are derived from durable audit rows and reconciled Alpaca state:

- Hit rate: percent of decision outcomes with positive next-close/next-hour return or positive realized exit P&L.
- Top-k hit rate: hit rate for decision outcomes whose recorded rank is <= 1, 3, 5, or 10.
- Turnover: filled notional divided by ending account equity.
- Slippage: average slippage in basis points from decision outcomes. If outcome slippage is absent, the report derives slippage from risk proposal price and fill price when both are available.
- Drawdown: maximum drawdown from account equity snapshots recorded for the report date.
- Per-symbol metrics: counts and aggregates by symbol for predictions, orders, fills, outcomes, blocks, scores, traded notional, slippage, returns, and P&L.
- Blocked counts: blocked risk decisions grouped by reason and symbol.

## Accounting Source Of Truth

Alpaca is the source of truth for account equity, cash, order status, fills, and current positions. SQLite is the audit trail for model predictions, durable decisions, decision outcomes, risk decisions, submitted orders, reconciled snapshots, and report inputs.

```mermaid
flowchart LR
  Alpaca[Alpaca Paper Account] -->|account, orders, fills, positions| Reconcile[Daily Reconciliation]
  Bot[Ironclad Trading Runtime] -->|predictions, decisions, outcomes, risk decisions, submitted orders| SQLite[(SQLite State)]
  Reconcile --> SQLite
  SQLite --> Report[Markdown + CSV Report]
```

## Hourly Trading Loop

`trade session start` runs the same decision pass repeatedly according to `trading.scan_interval_minutes`.

```mermaid
flowchart TD
  Start[Hourly Session Tick] --> Bars[Fetch Recent Daily + Hourly Bars]
  Bars --> Features[Build Latest Feature Row Per Symbol]
  Features --> Model[Score Approved Model]
  Model --> Rank[Rank Symbols]
  Rank --> Risk[Evaluate Risk Rules]
  Risk --> Orders{Dry Run?}
  Orders -->|yes| AuditDry[Record Predictions + Risk Decisions]
  Orders -->|no| Submit[Submit Alpaca Paper Orders]
  Submit --> AuditLive[Record Orders + Position Mirror]
  AuditDry --> OutcomeAudit[Record Decision Outcomes When Available]
  AuditLive --> OutcomeAudit
  AuditDry --> Next[Wait Scan Interval]
  AuditLive --> Next
```

## End-Of-Day Report Generation

```mermaid
flowchart TD
  Command[report daily] --> Account[Fetch Alpaca Account Snapshot]
  Command --> OrderFetch[Fetch Alpaca Orders For Date]
  Command --> PositionFetch[Fetch Alpaca Positions]
  Account --> State[(SQLite)]
  OrderFetch --> State
  PositionFetch --> State
  State --> Queries[Daily Queries]
  Queries --> Metrics[Derived Metrics]
  Metrics --> Markdown[reports/YYYY-MM-DD.md]
  Metrics --> CSV[reports/YYYY-MM-DD.csv]
```

## Review Checklist

After running the report, check:

- Reconciliation status is `reconciled`.
- Orders that were expected to fill have fill rows.
- No unexpected rejected, canceled, or open orders remain.
- Daily P&L and position values match the Alpaca paper dashboard.
- Risk notes explain every blocked decision.
- Report metrics explain hit rate, top-k results, turnover, slippage, drawdown, per-symbol activity, and blocked counts.
- Decision outcomes are present for any pass where outcome follow-up data was recorded.
- Open positions match what Alpaca shows.
