"""Alpaca trading adapter with a small fakes-friendly surface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ..errors import MissingDependencyError


@dataclass(frozen=True)
class SubmittedOrder:
    symbol: str
    side: str
    status: str
    alpaca_order_id: str | None = None
    raw: dict[str, Any] | None = None


class TradingAdapter(Protocol):
    def list_assets(self) -> list[Any]: ...

    def list_positions(self) -> list[Any]: ...

    def submit_market_order(
        self, symbol: str, side: str, notional: float | None = None, qty: float | None = None
    ) -> SubmittedOrder: ...

    def cancel_open_orders(self) -> int: ...


class AlpacaTradingAdapter:
    def __init__(self, trading_client: Any):
        self.trading_client = trading_client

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

    def submit_market_order(
        self, symbol: str, side: str, notional: float | None = None, qty: float | None = None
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
        )
        order = self.trading_client.submit_order(order_data=request)
        return SubmittedOrder(
            symbol=symbol,
            side=side,
            status=str(getattr(order, "status", "submitted")),
            alpaca_order_id=str(getattr(order, "id", "")) or None,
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
