"""Historical data fetch orchestration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from ..alpaca_io.market_data import Bar, MarketDataAdapter
from ..config import get_path, load_training_profiles
from ..universe import UniverseService
from .parquet_store import ParquetStore


def fetch_historical_data(
    config: dict[str, Any],
    profile_name: str,
    market_data_adapter: MarketDataAdapter,
    trading_adapter: Any | None = None,
) -> dict[str, Any]:
    profiles = load_training_profiles()
    profile = profiles[profile_name]
    symbols = UniverseService(config, trading_adapter=trading_adapter).resolve()
    max_symbols = int(profile.get("max_symbols", len(symbols)))
    symbols = symbols[:max_symbols]
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=int(profile["history_days"]))
    daily = market_data_adapter.get_stock_bars(symbols, profile["daily_timeframe"], start, end)
    hourly = market_data_adapter.get_stock_bars(symbols, profile["hourly_timeframe"], start, end)
    store = ParquetStore(get_path(config, "data.parquet_root", "data/parquet"))
    daily_path = store.write_records("bars", [_bar_record(bar) for bar in daily], partition="timeframe=1Day")
    hourly_path = store.write_records("bars", [_bar_record(bar) for bar in hourly], partition="timeframe=1Hour")
    return {
        "status": "fetched",
        "symbols": len(symbols),
        "daily_bars": len(daily),
        "hourly_bars": len(hourly),
        "daily_path": str(daily_path),
        "hourly_path": str(hourly_path),
    }


def _bar_record(bar: Bar) -> dict[str, Any]:
    return {
        "symbol": bar.symbol,
        "timestamp": bar.timestamp,
        "open": bar.open,
        "high": bar.high,
        "low": bar.low,
        "close": bar.close,
        "volume": bar.volume,
        "timeframe": bar.timeframe,
    }
