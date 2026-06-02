# Risk Engine

The risk engine evaluates proposed orders before the trading adapter can submit them.

Default rules are configured in `configs/bot.yaml`:

- long-only trading
- denylist
- max open positions
- max daily buy orders
- max single-position exposure
- max gross exposure
- minimum cash reserve
- minimum stock price
- minimum average dollar volume
- stop loss
- take profit
- trailing stop
- max hold days

The engine returns a decision with `allowed`, `reason`, and optional details. Runtime code should record every decision in SQLite.
