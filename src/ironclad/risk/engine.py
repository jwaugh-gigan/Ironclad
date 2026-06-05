"""Configurable risk engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class AccountSnapshot:
    cash: float
    equity: float


@dataclass(frozen=True)
class PositionSnapshot:
    symbol: str
    qty: float
    avg_entry_price: float
    opened_at: str
    market_value: float | None = None
    high_watermark: float | None = None


@dataclass(frozen=True)
class OrderProposal:
    symbol: str
    side: str
    notional: float | None = None
    qty: float | None = None
    price: float | None = None
    score: float | None = None
    reason: str = "model_signal"


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


class RiskEngine:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.risk = config.get("risk", {})
        self.filters = config.get("universe", {}).get("filters", {})

    def evaluate_order(
        self,
        proposal: OrderProposal,
        account: AccountSnapshot,
        positions: list[PositionSnapshot],
        daily_buy_count: int = 0,
        market_stats: dict[str, float] | None = None,
    ) -> RiskDecision:
        market_stats = market_stats or {}
        side = proposal.side.lower()
        if self.risk.get("long_only", True) and side not in {"buy", "sell"}:
            return RiskDecision(False, "long_only_blocks_order_side")
        if proposal.symbol in set(self.risk.get("denylist", [])):
            return RiskDecision(False, "symbol_denylisted")
        if side == "sell":
            return RiskDecision(True, "sell_order_allowed")
        if side != "buy":
            return RiskDecision(False, "unsupported_order_side")

        price = proposal.price if proposal.price is not None else market_stats.get("price")
        if price is not None and price < float(self.filters.get("min_price", 0)):
            return RiskDecision(False, "below_min_price", {"price": price})

        min_volume = self.filters.get("min_avg_dollar_volume")
        avg_volume = market_stats.get("avg_dollar_volume")
        if min_volume is not None and avg_volume is not None and avg_volume < float(min_volume):
            return RiskDecision(False, "below_min_avg_dollar_volume", {"avg_dollar_volume": avg_volume})

        if daily_buy_count >= int(self.risk.get("max_daily_buy_orders", 0)):
            return RiskDecision(False, "max_daily_buy_orders_reached")

        existing_symbols = {position.symbol for position in positions if position.qty > 0}
        if proposal.symbol not in existing_symbols and len(existing_symbols) >= int(
            self.risk.get("max_open_positions", 0)
        ):
            return RiskDecision(False, "max_open_positions_reached")

        notional = proposal.notional
        if notional is None and proposal.qty is not None and price is not None:
            notional = proposal.qty * price
        if notional is None or notional <= 0:
            return RiskDecision(False, "invalid_notional")

        max_single = account.equity * float(self.risk.get("max_single_position_exposure_pct", 0)) / 100
        existing_symbol_exposure = sum(
            position_value(position) for position in positions if position.symbol == proposal.symbol
        )
        if max_single > 0 and existing_symbol_exposure + notional > max_single:
            return RiskDecision(
                False,
                "max_single_position_exposure_exceeded",
                {"max": max_single, "current": existing_symbol_exposure},
            )

        current_exposure = sum(position_value(position) for position in positions)
        max_gross = account.equity * float(self.risk.get("max_gross_exposure_pct", 0)) / 100
        if max_gross > 0 and current_exposure + notional > max_gross:
            return RiskDecision(False, "max_gross_exposure_exceeded", {"max": max_gross})

        min_cash = account.equity * float(self.risk.get("min_cash_reserve_pct", 0)) / 100
        if account.cash - notional < min_cash:
            return RiskDecision(False, "min_cash_reserve_would_be_breached", {"min_cash": min_cash})

        return RiskDecision(True, "buy_order_allowed", {"notional": notional})

    def evaluate_exit(
        self,
        position: PositionSnapshot,
        current_price: float,
        model_score: float | None,
        now: datetime | None = None,
    ) -> RiskDecision:
        now = now or datetime.now(timezone.utc)
        stop_loss = float(self.risk.get("stop_loss_pct", 0)) / 100
        take_profit = float(self.risk.get("take_profit_pct", 0)) / 100
        trailing = float(self.risk.get("trailing_stop_pct", 0)) / 100
        hold_threshold = float(self.config.get("model", {}).get("hold_score_threshold", 0))

        if stop_loss and current_price <= position.avg_entry_price * (1 - stop_loss):
            return RiskDecision(True, "stop_loss_triggered")
        if take_profit and current_price >= position.avg_entry_price * (1 + take_profit):
            return RiskDecision(True, "take_profit_triggered")
        if trailing and position.high_watermark:
            if current_price <= position.high_watermark * (1 - trailing):
                return RiskDecision(True, "trailing_stop_triggered")
        if self._held_days(position, now) >= int(self.risk.get("max_hold_days", 0)):
            return RiskDecision(True, "max_hold_days_reached")
        if model_score is not None and model_score < hold_threshold:
            return RiskDecision(True, "model_below_hold_threshold")
        return RiskDecision(False, "hold_position")

    @staticmethod
    def _held_days(position: PositionSnapshot, now: datetime) -> int:
        opened = datetime.fromisoformat(position.opened_at.replace("Z", "+00:00"))
        if opened.tzinfo is None:
            opened = opened.replace(tzinfo=timezone.utc)
        return (now.date() - opened.date()).days


def position_value(position: PositionSnapshot) -> float:
    if position.market_value is not None:
        return max(0.0, position.market_value)
    return max(0.0, position.qty * position.avg_entry_price)
