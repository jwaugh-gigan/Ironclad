"""Daily + hourly feature builder."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from math import cos, pi, sin
from typing import Any


def build_hourly_feature_rows(
    hourly_bars: list[dict[str, Any]],
    daily_bars: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build tabular feature rows from hourly and daily bar dictionaries."""

    hourly_by_symbol = _group_sorted(hourly_bars)
    daily_by_symbol = _group_sorted(daily_bars)
    rows: list[dict[str, Any]] = []
    for symbol, bars in hourly_by_symbol.items():
        daily = daily_by_symbol.get(symbol, [])
        for index, bar in enumerate(bars):
            if index == 0:
                continue
            previous = bars[index - 1]
            next_daily = _next_after(daily, str(bar["timestamp"]))
            if next_daily is None:
                continue
            current_close = float(bar["close"])
            previous_close = float(previous["close"])
            daily_context = _latest_before(daily, str(bar["timestamp"]))
            previous_daily = _previous_before(daily, str(daily_context["timestamp"])) if daily_context else None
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
            rows.append(
                {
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
                    "label_next_close_return": float(next_daily["close"]) / current_close - 1,
                }
            )
    return rows


def _group_sorted(bars: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for bar in bars:
        grouped[str(bar["symbol"]).upper()].append(bar)
    for symbol in grouped:
        grouped[symbol].sort(key=lambda item: str(item["timestamp"]))
    return grouped


def _latest_before(bars: list[dict[str, Any]], timestamp: str) -> dict[str, Any] | None:
    candidates = [bar for bar in bars if str(bar["timestamp"]) <= timestamp]
    return candidates[-1] if candidates else None


def _previous_before(bars: list[dict[str, Any]], timestamp: str) -> dict[str, Any] | None:
    candidates = [bar for bar in bars if str(bar["timestamp"]) < timestamp]
    return candidates[-1] if candidates else None


def _next_after(bars: list[dict[str, Any]], timestamp: str) -> dict[str, Any] | None:
    for bar in bars:
        if str(bar["timestamp"]) > timestamp:
            return bar
    return None


def _safe_return(current: float, previous: float) -> float:
    if previous == 0:
        return 0.0
    return current / previous - 1


def _range_position(value: float, low: float, high: float) -> float:
    spread = high - low
    if spread == 0:
        return 0.5
    return max(0.0, min(1.0, (value - low) / spread))
