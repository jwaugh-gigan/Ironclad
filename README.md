# Ironclad

Ironclad is a paper-trading bot scaffold for Alpaca, TensorFlow, SQLite operational state, and Parquet research data.

The first implementation is intentionally paper-only and long-only. It proves the full trading loop on a small watchlist, then supports scaling to an S&P 500 universe and eventually active tradable US equities from Alpaca.

## Quick Start

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
ironclad config validate --config configs/bot.yaml
ironclad trade status --config configs/bot.yaml
```

See `docs/OPERATIONS.md` for setup and operating instructions.
