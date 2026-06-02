# Alpaca Setup

Create an Alpaca paper trading account and place credentials in `.env`:

```text
APCA_API_KEY_ID=...
APCA_API_SECRET_KEY=...
APCA_API_BASE_URL=https://paper-api.alpaca.markets
IRONCLAD_ENV=paper
```

V1 has a paper-only guard. Commands that create Alpaca clients fail if the endpoint is not the paper endpoint.

Use Alpaca assets to validate S&P and full-market universes before trading.

## Market Data Feed

`configs/bot.yaml` defaults to:

```yaml
data:
  market_data_plan: basic
  feed: iex
```

Alpaca Basic accounts cannot query recent SIP stock data. Use `feed: iex` for Basic-compatible fetches. Use `feed: sip` only after your Alpaca market-data subscription supports it.
