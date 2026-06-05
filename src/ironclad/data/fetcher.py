"""Historical data fetch orchestration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from ..alpaca_io.market_data import Bar, MarketDataAdapter
from ..config import get_path, load_training_profiles
from ..universe import UniverseService
from .parquet_store import ParquetStore


def fetch_historical_data(
    config: dict[str, Any],
    profile_name: str,
    market_data_adapter: MarketDataAdapter,
    trading_adapter: Any | None = None,
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    profiles = load_training_profiles()
    profile = profiles[profile_name]
    _emit_progress(progress_callback, "profile_loaded", {"profile": profile_name, "settings": profile})
    symbols = UniverseService(config, trading_adapter=trading_adapter).resolve()
    max_symbols = int(profile.get("max_symbols", len(symbols)))
    symbols = symbols[:max_symbols]
    _emit_progress(
        progress_callback,
        "universe_resolved",
        {"symbols": len(symbols), "mode": get_path(config, "universe.mode"), "max_symbols": max_symbols},
    )
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=int(profile["history_days"]))
    _emit_progress(
        progress_callback,
        "fetch_daily_started",
        {"timeframe": profile["daily_timeframe"], "start": start.isoformat(), "end": end.isoformat()},
    )
    daily = market_data_adapter.get_stock_bars(symbols, profile["daily_timeframe"], start, end)
    _emit_progress(progress_callback, "fetch_daily_finished", {"daily_bars": len(daily)})
    _emit_progress(
        progress_callback,
        "fetch_hourly_started",
        {"timeframe": profile["hourly_timeframe"], "start": start.isoformat(), "end": end.isoformat()},
    )
    hourly = market_data_adapter.get_stock_bars(symbols, profile["hourly_timeframe"], start, end)
    _emit_progress(progress_callback, "fetch_hourly_finished", {"hourly_bars": len(hourly)})
    store = ParquetStore(get_path(config, "data.parquet_root", "data/parquet"))
    _emit_progress(progress_callback, "write_daily_started", {"records": len(daily)})
    daily_path = store.write_records("bars", [_bar_record(bar) for bar in daily], partition="timeframe=1Day")
    _emit_progress(progress_callback, "write_daily_finished", {"path": str(daily_path)})
    _emit_progress(progress_callback, "write_hourly_started", {"records": len(hourly)})
    hourly_path = store.write_records("bars", [_bar_record(bar) for bar in hourly], partition="timeframe=1Hour")
    _emit_progress(progress_callback, "write_hourly_finished", {"path": str(hourly_path)})
    _emit_progress(
        progress_callback,
        "finished",
        {"symbols": len(symbols), "daily_bars": len(daily), "hourly_bars": len(hourly)},
    )
    return {
        "status": "fetched",
        "symbols": len(symbols),
        "daily_bars": len(daily),
        "hourly_bars": len(hourly),
        "daily_path": str(daily_path),
        "hourly_path": str(hourly_path),
    }


def _emit_progress(
    progress_callback: Callable[[str, dict[str, Any]], None] | None,
    step: str,
    details: dict[str, Any],
) -> None:
    if progress_callback is not None:
        progress_callback(step, details)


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
