# Scaling

Ironclad scales through universe modes:

1. `watchlist`: first end-to-end acceptance target.
2. `sp500`: local S&P 500 file in `configs/universes/sp500.yaml`.
3. `full_market`: active tradable US equities from Alpaca assets.

For Basic-compatible data usage, scan large universes through rate-limited REST batches and refresh live data only for open positions plus top candidates.

Historical bars, features, and predictions belong in Parquet. Operational state belongs in SQLite.

Hardware profiles live in `configs/training_profiles.yaml`:

- `macbook`
- `single_gpu`
- `dgx`

Model code should remain swappable as data volume grows.
