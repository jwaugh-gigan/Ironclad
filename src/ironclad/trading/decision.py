"""Trading decision helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..alpaca_io.calendar import can_sell_after_next_trading_day
from ..risk import OrderProposal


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


def sell_eligibility(opened_at: str, now: str, trading_days: list[str] | None = None) -> bool:
    return can_sell_after_next_trading_day(opened_at, now=now, trading_days=trading_days)
