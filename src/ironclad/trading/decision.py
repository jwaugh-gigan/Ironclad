"""Trading decision helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..alpaca_io.calendar import can_sell_after_next_trading_day
from ..risk import AccountSnapshot, OrderProposal, PositionSnapshot, position_value


@dataclass(frozen=True)
class Prediction:
    symbol: str
    score: float
    price: float | None = None


def build_buy_proposals(
    predictions: Iterable[Prediction],
    default_notional: float,
    top_n: int,
    min_score: float = 0.0,
    confidence_scale: bool = True,
    min_notional: float | None = None,
    max_notional: float | None = None,
) -> list[OrderProposal]:
    ranked = sorted(predictions, key=lambda item: item.score, reverse=True)
    proposals: list[OrderProposal] = []
    for prediction in ranked:
        if prediction.score < min_score:
            continue
        notional = default_notional
        if confidence_scale:
            notional *= max(0.25, min(2.0, 1 + prediction.score))
        if min_notional is not None:
            notional = max(min_notional, notional)
        if max_notional is not None:
            notional = min(max_notional, notional)
        proposals.append(
            OrderProposal(
                symbol=prediction.symbol,
                side="buy",
                notional=round(notional, 2),
                price=prediction.price,
                score=prediction.score,
            )
        )
        if len(proposals) >= top_n:
            break
    return proposals


def build_fully_invested_buy_proposals(
    predictions: Iterable[Prediction],
    account: AccountSnapshot,
    positions: list[PositionSnapshot],
    config: dict,
) -> list[OrderProposal]:
    sizing = config.get("position_sizing", {})
    risk = config.get("risk", {})
    ranked = [
        prediction
        for prediction in sorted(predictions, key=lambda item: item.score, reverse=True)
        if prediction.score >= float(config.get("model", {}).get("buy_score_threshold", 0))
    ]
    max_orders = int(sizing.get("max_new_positions_per_pass") or config.get("trading", {}).get("buy_top_n", 1))
    ranked = ranked[:max(0, max_orders)]
    if not ranked:
        return []

    min_notional = float(sizing.get("min_order_notional", 0))
    max_notional = float(sizing.get("max_order_notional", 0))
    cash_reserve = account.equity * float(sizing.get("target_cash_reserve_pct", 0)) / 100
    gross_cap = account.equity * float(risk.get("max_gross_exposure_pct", 100)) / 100
    current_exposure = sum(position_value(position) for position in positions)
    investable = min(max(0.0, account.cash - cash_reserve), max(0.0, gross_cap - current_exposure))
    if investable < min_notional:
        return []

    max_single = account.equity * float(risk.get("max_single_position_exposure_pct", 0)) / 100
    exposure_by_symbol: dict[str, float] = {}
    for position in positions:
        exposure_by_symbol[position.symbol] = exposure_by_symbol.get(position.symbol, 0.0) + position_value(position)

    proposals: list[OrderProposal] = []
    remaining_cash = investable
    for index, prediction in enumerate(ranked):
        remaining_slots = len(ranked) - index
        target_notional = remaining_cash / remaining_slots if remaining_slots else remaining_cash
        if max_notional > 0:
            target_notional = min(target_notional, max_notional)
        if max_single > 0:
            remaining_symbol_capacity = max(0.0, max_single - exposure_by_symbol.get(prediction.symbol, 0.0))
            target_notional = min(target_notional, remaining_symbol_capacity)
        if target_notional < min_notional:
            continue
        notional = round(target_notional, 2)
        proposals.append(
            OrderProposal(
                symbol=prediction.symbol,
                side="buy",
                notional=notional,
                price=prediction.price,
                score=prediction.score,
                reason="fully_invested_model_signal",
            )
        )
        remaining_cash -= notional
        exposure_by_symbol[prediction.symbol] = exposure_by_symbol.get(prediction.symbol, 0.0) + notional
        if remaining_cash < min_notional:
            break
    return proposals


def sell_eligibility(opened_at: str, now: str, trading_days: list[str] | None = None) -> bool:
    return can_sell_after_next_trading_day(opened_at, now=now, trading_days=trading_days)
