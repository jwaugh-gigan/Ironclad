"""Daily + hourly feature builder."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from math import cos, pi, sin
from typing import Any, Callable


def build_hourly_feature_rows(
    hourly_bars: list[dict[str, Any]],
    daily_bars: list[dict[str, Any]],
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Build tabular feature rows from hourly and daily bar dictionaries."""

    hourly_by_symbol = _group_sorted(hourly_bars)
    daily_by_symbol = _group_sorted(daily_bars)
    rows: list[dict[str, Any]] = []
    total_symbols = len(hourly_by_symbol)
    for processed_symbols, (symbol, bars) in enumerate(hourly_by_symbol.items(), start=1):
        daily = daily_by_symbol.get(symbol, [])
        for index, bar in enumerate(bars):
            if index == 0:
                continue
            previous = bars[index - 1]
            next_daily = _next_after(daily, str(bar["timestamp"]))
            if next_daily is None:
                continue
            daily_context = _latest_completed_daily_before(daily, str(bar["timestamp"]))
            if daily_context is None:
                continue
            previous_daily = _latest_completed_daily_before(daily, str(daily_context["timestamp"]))
            rows.append(
                _feature_row(
                    symbol=symbol,
                    bar=bar,
                    previous=previous,
                    daily_context=daily_context,
                    previous_daily=previous_daily,
                    next_daily=next_daily,
                )
            )
        if _should_report_symbol_progress(processed_symbols, total_symbols):
            _emit_progress(
                progress_callback,
                "build_rows_progress",
                {
                    "processed_symbols": processed_symbols,
                    "total_symbols": total_symbols,
                    "feature_rows": len(rows),
                    "symbol": symbol,
                },
            )
    return rows


def build_latest_feature_rows(
    hourly_bars: list[dict[str, Any]],
    daily_bars: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build one unlabeled inference row per symbol from the latest hourly bar."""

    hourly_by_symbol = _group_sorted(hourly_bars)
    daily_by_symbol = _group_sorted(daily_bars)
    rows: list[dict[str, Any]] = []
    for symbol, bars in hourly_by_symbol.items():
        if len(bars) < 2:
            continue
        bar = bars[-1]
        previous = bars[-2]
        daily = daily_by_symbol.get(symbol, [])
        daily_context = _latest_completed_daily_before(daily, str(bar["timestamp"]))
        if daily_context is None:
            continue
        previous_daily = _latest_completed_daily_before(daily, str(daily_context["timestamp"]))
        rows.append(
            _feature_row(
                symbol=symbol,
                bar=bar,
                previous=previous,
                daily_context=daily_context,
                previous_daily=previous_daily,
                next_daily=None,
            )
        )
    return rows


def _feature_row(
    symbol: str,
    bar: dict[str, Any],
    previous: dict[str, Any],
    daily_context: dict[str, Any] | None,
    previous_daily: dict[str, Any] | None,
    next_daily: dict[str, Any] | None,
) -> dict[str, Any]:
    current_close = float(bar["close"])
    previous_close = float(previous["close"])
    timestamp = datetime.fromisoformat(str(bar["timestamp"]).replace("Z", "+00:00"))
    open_price = float(bar.get("open", current_close))
    high = float(bar.get("high", max(open_price, current_close)))
    low = float(bar.get("low", min(open_price, current_close)))
    volume = float(bar.get("volume", 0))
    previous_volume = float(previous.get("volume", 0))
    daily_close = float(daily_context["close"]) if daily_context else current_close
    daily_open = float(daily_context.get("open", daily_close)) if daily_context else daily_close
    daily_high = float(daily_context.get("high", daily_close)) if daily_context else daily_close
    daily_low = float(daily_context.get("low", daily_close)) if daily_context else daily_close
    daily_volume = float(daily_context.get("volume", 0)) if daily_context else 0.0
    previous_daily_close = float(previous_daily["close"]) if previous_daily else daily_close
    previous_daily_volume = float(previous_daily.get("volume", 0)) if previous_daily else daily_volume
    hour_angle = 2 * pi * timestamp.hour / 24
    row = {
        "symbol": symbol,
        "timestamp": bar["timestamp"],
        "hour": timestamp.hour,
        "hour_sin": sin(hour_angle),
        "hour_cos": cos(hour_angle),
        "open": open_price,
        "high": high,
        "low": low,
        "close": current_close,
        "volume": volume,
        "hour_return": _safe_return(current_close, previous_close),
        "close_to_open_return": _safe_return(current_close, open_price),
        "hour_range_pct": _safe_return(high, low),
        "hour_close_position": _range_position(current_close, low, high),
        "volume_change_1h": _safe_return(volume, previous_volume),
        "daily_open": daily_open,
        "daily_high": daily_high,
        "daily_low": daily_low,
        "daily_close": daily_close,
        "daily_volume": daily_volume,
        "daily_return": _safe_return(daily_close, previous_daily_close),
        "daily_range_pct": _safe_return(daily_high, daily_low),
        "daily_close_position": _range_position(daily_close, daily_low, daily_high),
        "daily_volume_change": _safe_return(daily_volume, previous_daily_volume),
        "close_vs_daily_close": _safe_return(current_close, daily_close),
    }
    if next_daily is not None:
        row["label_next_close_return"] = float(next_daily["close"]) / current_close - 1
    return row


def _group_sorted(bars: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for bar in bars:
        grouped[str(bar["symbol"]).upper()].append(bar)
    for symbol in grouped:
        grouped[symbol].sort(key=lambda item: str(item["timestamp"]))
    return grouped


def _should_report_symbol_progress(processed_symbols: int, total_symbols: int) -> bool:
    return processed_symbols == 1 or processed_symbols == total_symbols or processed_symbols % 10 == 0


def _emit_progress(
    progress_callback: Callable[[str, dict[str, Any]], None] | None,
    step: str,
    details: dict[str, Any],
) -> None:
    if progress_callback is not None:
        progress_callback(step, details)


def _latest_completed_daily_before(bars: list[dict[str, Any]], timestamp: str) -> dict[str, Any] | None:
    timestamp_date = _parse_timestamp(timestamp).date()
    candidates = [bar for bar in bars if _parse_timestamp(str(bar["timestamp"])).date() < timestamp_date]
    return candidates[-1] if candidates else None


def _next_after(bars: list[dict[str, Any]], timestamp: str) -> dict[str, Any] | None:
    target = _parse_timestamp(timestamp)
    for bar in bars:
        if _parse_timestamp(str(bar["timestamp"])) > target:
            return bar
    return None


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _safe_return(current: float, previous: float) -> float:
    if previous == 0:
        return 0.0
    return current / previous - 1


def _range_position(value: float, low: float, high: float) -> float:
    spread = high - low
    if spread == 0:
        return 0.5
    return max(0.0, min(1.0, (value - low) / spread))
