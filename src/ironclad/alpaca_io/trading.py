"""Alpaca trading adapter with a small fakes-friendly surface."""

from __future__ import annotations

from datetime import datetime
from dataclasses import dataclass
from typing import Any, Protocol

from ..errors import MissingDependencyError


@dataclass(frozen=True)
class SubmittedOrder:
    symbol: str
    side: str
    status: str
    alpaca_order_id: str | None = None
    client_order_id: str | None = None
    raw: dict[str, Any] | None = None


class TradingAdapter(Protocol):
    def get_account(self) -> Any: ...

    def list_assets(self) -> list[Any]: ...

    def list_positions(self) -> list[Any]: ...

    def list_orders(
        self,
        status: str = "all",
        after: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = 500,
        direction: str | None = "asc",
        nested: bool = True,
    ) -> list[Any]: ...

    def get_portfolio_history(
        self,
        period: str | None = None,
        timeframe: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> Any: ...

    def submit_market_order(
        self,
        symbol: str,
        side: str,
        notional: float | None = None,
        qty: float | None = None,
        client_order_id: str | None = None,
    ) -> SubmittedOrder: ...

    def cancel_open_orders(self) -> int: ...


class AlpacaTradingAdapter:
    def __init__(self, trading_client: Any):
        self.trading_client = trading_client

    def get_account(self) -> Any:
        return self.trading_client.get_account()

    def list_assets(self) -> list[Any]:
        try:
            from alpaca.trading.requests import GetAssetsRequest  # type: ignore
            from alpaca.trading.enums import AssetClass, AssetStatus  # type: ignore
        except ModuleNotFoundError as exc:
            raise MissingDependencyError("Install alpaca-py to list Alpaca assets") from exc
        request = GetAssetsRequest(asset_class=AssetClass.US_EQUITY, status=AssetStatus.ACTIVE)
        return list(self.trading_client.get_all_assets(request))

    def list_positions(self) -> list[Any]:
        return list(self.trading_client.get_all_positions())

    def list_orders(
        self,
        status: str = "all",
        after: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = 500,
        direction: str | None = "asc",
        nested: bool = True,
    ) -> list[Any]:
        try:
            from alpaca.common.enums import Sort  # type: ignore
            from alpaca.trading.enums import QueryOrderStatus  # type: ignore
            from alpaca.trading.requests import GetOrdersRequest  # type: ignore
        except ModuleNotFoundError as exc:
            raise MissingDependencyError("Install alpaca-py to list Alpaca orders") from exc
        request = GetOrdersRequest(
            status=_order_status(status, QueryOrderStatus),
            limit=limit,
            after=after,
            until=until,
            direction=_sort_direction(direction, Sort),
            nested=nested,
        )
        return list(self.trading_client.get_orders(filter=request))

    def get_portfolio_history(
        self,
        period: str | None = None,
        timeframe: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> Any:
        try:
            from alpaca.trading.requests import GetPortfolioHistoryRequest  # type: ignore
        except ModuleNotFoundError as exc:
            raise MissingDependencyError("Install alpaca-py to get Alpaca portfolio history") from exc
        request = GetPortfolioHistoryRequest(period=period, timeframe=timeframe, start=start, end=end)
        return self.trading_client.get_portfolio_history(history_filter=request)

    def submit_market_order(
        self,
        symbol: str,
        side: str,
        notional: float | None = None,
        qty: float | None = None,
        client_order_id: str | None = None,
    ) -> SubmittedOrder:
        try:
            from alpaca.trading.enums import OrderSide, TimeInForce  # type: ignore
            from alpaca.trading.requests import MarketOrderRequest  # type: ignore
        except ModuleNotFoundError as exc:
            raise MissingDependencyError("Install alpaca-py to submit Alpaca orders") from exc
        request = MarketOrderRequest(
            symbol=symbol,
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            notional=notional,
            qty=qty,
            client_order_id=client_order_id,
        )
        order = self.trading_client.submit_order(order_data=request)
        return SubmittedOrder(
            symbol=symbol,
            side=side,
            status=str(getattr(order, "status", "submitted")),
            alpaca_order_id=str(getattr(order, "id", "")) or None,
            client_order_id=str(getattr(order, "client_order_id", client_order_id or "")) or None,
            raw=_object_to_dict(order),
        )

    def cancel_open_orders(self) -> int:
        orders = self.trading_client.get_orders()
        count = 0
        for order in orders:
            self.trading_client.cancel_order_by_id(order.id)
            count += 1
        return count


def _object_to_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict"):
        return value.dict()
    return {"repr": repr(value)}


def _order_status(value: str, status_cls: Any) -> Any:
    normalized = value.lower()
    if normalized == "all":
        return status_cls.ALL
    if normalized == "open":
        return status_cls.OPEN
    if normalized in {"closed", "done"}:
        return status_cls.CLOSED
    raise ValueError(f"Unsupported Alpaca order status query: {value}")


def _sort_direction(value: str | None, sort_cls: Any) -> Any:
    if value is None:
        return None
    normalized = value.lower()
    if normalized == "asc":
        return sort_cls.ASC
    if normalized == "desc":
        return sort_cls.DESC
    raise ValueError(f"Unsupported Alpaca sort direction: {value}")
