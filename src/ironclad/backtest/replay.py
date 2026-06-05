"""Hourly replay backtest skeleton using the live risk and sell rules."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from math import sqrt
from statistics import mean, pstdev
from typing import Any, Iterable

from ..alpaca_io.calendar import can_sell_after_next_trading_day
from ..config import get_path
from ..risk import AccountSnapshot, OrderProposal, PositionSnapshot, RiskEngine, position_value
from ..trading import Prediction, build_buy_proposals, build_fully_invested_buy_proposals


@dataclass(frozen=True)
class ReplayEvent:
    timestamp: str
    predictions: list[Prediction]
    prices: dict[str, float]
    market_stats: dict[str, dict[str, float]] | None = None


class HourlyReplayBacktester:
    def __init__(self, config: dict, starting_cash: float = 100000.0):
        self.config = config
        self.starting_cash = starting_cash
        self.risk_engine = RiskEngine(config)
        self.slippage_bps = float(get_path(config, "backtest.slippage_bps", 0))

    def run(self, events: Iterable[ReplayEvent]) -> dict[str, Any]:
        cash = self.starting_cash
        positions: dict[str, PositionSnapshot] = {}
        trades = 0
        rule_violations = 0
        rule_violations_by_reason: Counter[str] = Counter()
        risk_blocks = 0
        risk_blocks_by_reason: Counter[str] = Counter()
        equity_curve = [self.starting_cash]
        buy_counts_by_day: dict[str, int] = {}
        last_buy_day_by_symbol: dict[str, str] = {}
        for event in events:
            positions = _priced_positions(positions, event.prices)
            equity = _mark_to_market(cash, positions, event.prices)
            account = AccountSnapshot(cash=cash, equity=equity)
            event_day = event.timestamp[:10]
            daily_buy_count = buy_counts_by_day.get(event_day, 0)

            for symbol, position in list(positions.items()):
                if last_buy_day_by_symbol.get(symbol) == event_day:
                    continue
                if not can_sell_after_next_trading_day(position.opened_at, event.timestamp):
                    continue
                price = event.prices.get(symbol)
                if price is None:
                    continue
                fill_price = _apply_slippage(price, self.slippage_bps, "sell")
                score = next((prediction.score for prediction in event.predictions if prediction.symbol == symbol), None)
                current_position = PositionSnapshot(
                    symbol=position.symbol,
                    qty=position.qty,
                    avg_entry_price=position.avg_entry_price,
                    opened_at=position.opened_at,
                    market_value=position.qty * fill_price,
                    high_watermark=max(position.high_watermark or fill_price, fill_price),
                )
                positions[symbol] = current_position
                exit_decision = self.risk_engine.evaluate_exit(
                    current_position,
                    fill_price,
                    score,
                    now=_parse_timestamp(event.timestamp),
                )
                if exit_decision.allowed:
                    cash += current_position.qty * fill_price
                    del positions[symbol]
                    trades += 1

            equity = _mark_to_market(cash, positions, event.prices)
            account = AccountSnapshot(cash=cash, equity=equity)
            proposals = _buy_proposals(self.config, event.predictions, account, list(positions.values()))
            sizing_mode = str(get_path(self.config, "position_sizing.mode", "fixed")).lower()
            allow_top_up_existing = sizing_mode == "fully_invested" and bool(
                get_path(self.config, "position_sizing.rebalance_existing_positions", True)
            )
            for proposal in proposals:
                if proposal.symbol in positions and not allow_top_up_existing:
                    continue
                stats = dict((event.market_stats or {}).get(proposal.symbol, {}))
                price = stats.get("price") or event.prices.get(proposal.symbol, proposal.price or 0)
                if price <= 0:
                    rule_violations += 1
                    rule_violations_by_reason["invalid_buy_price"] += 1
                    continue
                fill_price = _apply_slippage(price, self.slippage_bps, "buy")
                stats["price"] = fill_price
                decision = self.risk_engine.evaluate_order(
                    OrderProposal(
                        symbol=proposal.symbol,
                        side="buy",
                        notional=proposal.notional,
                        price=fill_price,
                        score=proposal.score,
                        reason=proposal.reason,
                    ),
                    account,
                    list(positions.values()),
                    daily_buy_count=daily_buy_count,
                    market_stats=stats,
                )
                notional = float(decision.details.get("notional", proposal.notional or 0))
                if decision.allowed and notional > 0:
                    qty = notional / fill_price
                    positions[proposal.symbol] = _add_or_update_position(
                        positions.get(proposal.symbol),
                        proposal.symbol,
                        qty=qty,
                        notional=notional,
                        fill_price=fill_price,
                        opened_at=event.timestamp,
                    )
                    cash -= notional
                    trades += 1
                    daily_buy_count += 1
                    last_buy_day_by_symbol[proposal.symbol] = event_day
                    buy_counts_by_day[event_day] = daily_buy_count
                    account = AccountSnapshot(cash=cash, equity=_mark_to_market(cash, positions, event.prices))
                elif not decision.allowed:
                    risk_blocks += 1
                    risk_blocks_by_reason[decision.reason] += 1
            equity_curve.append(_mark_to_market(cash, positions, event.prices))

        final_equity = equity_curve[-1] if equity_curve else self.starting_cash
        total_return = (final_equity - self.starting_cash) / self.starting_cash
        return {
            "total_return": total_return,
            "final_equity": final_equity,
            "sharpe": _sharpe(equity_curve),
            "max_drawdown_pct": _max_drawdown_pct(equity_curve),
            "trades": trades,
            "rule_violations": rule_violations,
            "rule_violations_by_reason": dict(sorted(rule_violations_by_reason.items())),
            "risk_blocks": risk_blocks,
            "risk_blocks_by_reason": dict(sorted(risk_blocks_by_reason.items())),
        }


def _apply_slippage(price: float, slippage_bps: float, side: str) -> float:
    multiplier = slippage_bps / 10000
    if side == "buy":
        return price * (1 + multiplier)
    return price * (1 - multiplier)


def _buy_proposals(
    config: dict,
    predictions: list[Prediction],
    account: AccountSnapshot,
    positions: list[PositionSnapshot],
) -> list[OrderProposal]:
    sizing = config.get("position_sizing", {})
    if str(sizing.get("mode", "fixed")).lower() == "fully_invested":
        return build_fully_invested_buy_proposals(predictions, account, positions, config)
    return build_buy_proposals(
        predictions,
        default_notional=float(sizing["default_order_notional"]),
        top_n=int(config["trading"]["buy_top_n"]),
        min_score=float(config["model"].get("buy_score_threshold", 0)),
        confidence_scale=bool(sizing.get("confidence_scale", True)),
        min_notional=float(sizing.get("min_order_notional", 0)),
        max_notional=float(sizing.get("max_order_notional", 0)),
    )


def _add_or_update_position(
    position: PositionSnapshot | None,
    symbol: str,
    qty: float,
    notional: float,
    fill_price: float,
    opened_at: str,
) -> PositionSnapshot:
    if position is None:
        return PositionSnapshot(
            symbol,
            qty=qty,
            avg_entry_price=fill_price,
            opened_at=opened_at,
            market_value=notional,
            high_watermark=fill_price,
        )
    existing_value = position.qty * position.avg_entry_price
    new_qty = position.qty + qty
    avg_entry_price = (existing_value + notional) / new_qty if new_qty else fill_price
    return PositionSnapshot(
        symbol,
        qty=new_qty,
        avg_entry_price=avg_entry_price,
        opened_at=position.opened_at,
        market_value=position_value(position) + notional,
        high_watermark=max(position.high_watermark or fill_price, fill_price),
    )


def _priced_positions(
    positions: dict[str, PositionSnapshot],
    prices: dict[str, float],
) -> dict[str, PositionSnapshot]:
    priced: dict[str, PositionSnapshot] = {}
    for symbol, position in positions.items():
        price = prices.get(symbol, position.avg_entry_price)
        priced[symbol] = PositionSnapshot(
            symbol=position.symbol,
            qty=position.qty,
            avg_entry_price=position.avg_entry_price,
            opened_at=position.opened_at,
            market_value=position.qty * price,
            high_watermark=max(position.high_watermark or price, price),
        )
    return priced


def _mark_to_market(cash: float, positions: dict[str, PositionSnapshot], prices: dict[str, float]) -> float:
    position_value = 0.0
    for symbol, position in positions.items():
        price = prices.get(symbol, position.avg_entry_price)
        position_value += position.qty * price
    return cash + position_value


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _sharpe(equity_curve: list[float]) -> float:
    returns = [
        equity_curve[index] / equity_curve[index - 1] - 1
        for index in range(1, len(equity_curve))
        if equity_curve[index - 1] > 0
    ]
    if len(returns) < 2:
        return 0.0
    volatility = pstdev(returns)
    if volatility == 0:
        return 0.0
    return mean(returns) / volatility * sqrt(252 * 6.5)


def _max_drawdown_pct(equity_curve: list[float]) -> float:
    peak = equity_curve[0] if equity_curve else 0
    max_drawdown = 0.0
    for equity in equity_curve:
        peak = max(peak, equity)
        if peak:
            max_drawdown = min(max_drawdown, equity / peak - 1)
    return abs(max_drawdown) * 100
