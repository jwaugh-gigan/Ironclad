"""Trading calendar helpers."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Iterable


def parse_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    cleaned = value.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(cleaned).date()
    except ValueError:
        return date.fromisoformat(value[:10])


def utc_datetime(value: datetime | str | None = None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def next_trading_day(
    start: date | datetime | str,
    trading_days: Iterable[date | datetime | str] | None = None,
) -> date:
    start_date = parse_date(start)
    if trading_days is not None:
        candidates = sorted(parse_date(item) for item in trading_days)
        for candidate in candidates:
            if candidate > start_date:
                return candidate
    cursor = start_date + timedelta(days=1)
    while cursor.weekday() >= 5:
        cursor += timedelta(days=1)
    return cursor


def can_sell_after_next_trading_day(
    opened_at: date | datetime | str,
    now: date | datetime | str | None = None,
    trading_days: Iterable[date | datetime | str] | None = None,
) -> bool:
    opened_date = parse_date(opened_at)
    current_date = parse_date(utc_datetime(now))
    return current_date >= next_trading_day(opened_date, trading_days=trading_days)
