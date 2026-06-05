"""Alpaca accounting reconciliation."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from typing import Any
from zoneinfo import ZoneInfo

from ..state import StateStore


def reconcile_alpaca_day(
    store: StateStore,
    trading_adapter: Any,
    report_date: str,
) -> dict[str, Any]:
    """Sync Alpaca account, orders, fills, and positions into SQLite."""

    start, end = _market_date_bounds(report_date)
    account = trading_adapter.get_account()
    account_raw = _object_to_dict(account)
    portfolio_history_raw: dict[str, Any] = {}
    try:
        portfolio_history_raw = _object_to_dict(
            trading_adapter.get_portfolio_history(period="1D", timeframe="1H", start=start, end=end)
        )
    except Exception as exc:  # Portfolio history is useful, but not required for order reconciliation.
        portfolio_history_raw = {"error": str(exc)}
    store.record_account_snapshot(
        cash=_read_float(account, "cash", 0),
        equity=_read_float(account, "equity", 0),
        buying_power=_read_optional_float(account, "buying_power"),
        portfolio_value=_read_optional_float(account, "portfolio_value"),
        raw={"account": account_raw, "portfolio_history": portfolio_history_raw},
    )

    orders = trading_adapter.list_orders(status="all", after=start, until=end, nested=True)
    reconciled_orders = 0
    reconciled_fills = 0
    for order in orders:
        order_record = _order_record(order)
        order_id = store.upsert_order(**order_record)
        fills = _fills_from_order(order)
        store.replace_order_fills(
            order_id=order_id,
            symbol=order_record["symbol"],
            side=order_record["side"],
            fills=fills,
            alpaca_order_id=order_record["alpaca_order_id"],
        )
        reconciled_orders += 1
        reconciled_fills += len(fills)

    positions = [_position_record(position) for position in trading_adapter.list_positions()]
    store.sync_positions(positions)
    return {
        "status": "reconciled",
        "date": report_date,
        "orders": reconciled_orders,
        "fills": reconciled_fills,
        "positions": len(positions),
        "portfolio_history_error": portfolio_history_raw.get("error"),
    }


def _market_date_bounds(report_date: str) -> tuple[datetime, datetime]:
    day = date.fromisoformat(report_date)
    eastern = ZoneInfo("America/New_York")
    start = datetime.combine(day, time.min, tzinfo=eastern)
    end = datetime.combine(day, time.max, tzinfo=eastern)
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)


def _order_record(order: Any) -> dict[str, Any]:
    raw = _object_to_dict(order)
    return {
        "symbol": str(_read(order, "symbol", "")).upper(),
        "side": _enum_value(_read(order, "side", "")),
        "status": _enum_value(_read(order, "status", "")),
        "qty": _read_optional_float(order, "qty"),
        "notional": _read_optional_float(order, "notional"),
        "alpaca_order_id": _optional_text(_read(order, "id", None)),
        "client_order_id": _optional_text(_read(order, "client_order_id", None)),
        "submitted_at": _iso(_read(order, "submitted_at", None) or _read(order, "created_at", None)),
        "filled_qty": _read_optional_float(order, "filled_qty"),
        "filled_avg_price": _read_optional_float(order, "filled_avg_price"),
        "raw": raw,
    }


def _fills_from_order(order: Any) -> list[dict[str, Any]]:
    filled_qty = _read_optional_float(order, "filled_qty")
    filled_avg_price = _read_optional_float(order, "filled_avg_price")
    if not filled_qty or filled_qty <= 0 or not filled_avg_price:
        return []
    filled_at = (
        _read(order, "filled_at", None)
        or _read(order, "updated_at", None)
        or _read(order, "submitted_at", None)
        or datetime.now(timezone.utc)
    )
    return [
        {
            "qty": filled_qty,
            "price": filled_avg_price,
            "filled_at": _iso(filled_at),
            "raw": _object_to_dict(order),
        }
    ]


def _position_record(position: Any) -> dict[str, Any]:
    return {
        "symbol": str(_read(position, "symbol", "")).upper(),
        "qty": _read_float(position, "qty", 0),
        "avg_entry_price": _read_float(position, "avg_entry_price", 0),
        "market_value": _read_optional_float(position, "market_value"),
        "current_price": _read_optional_float(position, "current_price"),
        "unrealized_pl": _read_optional_float(position, "unrealized_pl"),
        "raw": _object_to_dict(position),
    }


def _read(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _read_float(value: Any, name: str, default: float) -> float:
    raw = _read(value, name, default)
    if raw is None or raw == "":
        return default
    return float(raw)


def _read_optional_float(value: Any, name: str) -> float | None:
    raw = _read(value, name, None)
    if raw is None or raw == "":
        return None
    return float(raw)


def _optional_text(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


def _enum_value(value: Any) -> str:
    if hasattr(value, "value"):
        return str(value.value).lower()
    text = str(value)
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text.lower()


def _iso(value: Any) -> str:
    if value is None:
        return datetime.now(timezone.utc).isoformat()
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    return str(value)


def _object_to_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict"):
        return value.dict()
    return {"repr": repr(value)}
