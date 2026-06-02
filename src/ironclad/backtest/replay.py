"""Hourly replay backtest skeleton using the live risk and sell rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..alpaca_io.calendar import can_sell_after_next_trading_day
from ..risk import AccountSnapshot, OrderProposal, PositionSnapshot, RiskEngine
from ..trading import Prediction, build_buy_proposals


@dataclass(frozen=True)
class ReplayEvent:
    timestamp: str
    predictions: list[Prediction]
    prices: dict[str, float]


class HourlyReplayBacktester:
    def __init__(self, config: dict, starting_cash: float = 100000.0):
        self.config = config
        self.starting_cash = starting_cash
        self.risk_engine = RiskEngine(config)

    def run(self, events: Iterable[ReplayEvent]) -> dict[str, float | int]:
        cash = self.starting_cash
        positions: dict[str, PositionSnapshot] = {}
        trades = 0
        rule_violations = 0
        for event in events:
            account = AccountSnapshot(cash=cash, equity=self.starting_cash)
            proposals = build_buy_proposals(
                event.predictions,
                default_notional=float(self.config["position_sizing"]["default_order_notional"]),
                top_n=int(self.config["trading"]["buy_top_n"]),
                min_score=float(self.config["model"].get("buy_score_threshold", 0)),
                confidence_scale=bool(self.config["position_sizing"].get("confidence_scale", True)),
                min_notional=float(self.config["position_sizing"].get("min_order_notional", 0)),
                max_notional=float(self.config["position_sizing"].get("max_order_notional", 0)),
            )
            for proposal in proposals:
                if proposal.symbol in positions:
                    continue
                price = event.prices.get(proposal.symbol, proposal.price or 0)
                decision = self.risk_engine.evaluate_order(
                    OrderProposal(
                        symbol=proposal.symbol,
                        side="buy",
                        notional=proposal.notional,
                        price=price,
                        score=proposal.score,
                    ),
                    account,
                    list(positions.values()),
                    daily_buy_count=trades,
                    market_stats={"price": price, "avg_dollar_volume": 999999999},
                )
                if decision.allowed and proposal.notional:
                    qty = proposal.notional / price if price else 0
                    positions[proposal.symbol] = PositionSnapshot(
                        proposal.symbol,
                        qty=qty,
                        avg_entry_price=price,
                        opened_at=event.timestamp,
                        market_value=proposal.notional,
                        high_watermark=price,
                    )
                    cash -= proposal.notional
                    trades += 1
                elif decision.reason == "trading_rule_violations":
                    rule_violations += 1

            for symbol, position in list(positions.items()):
                if not can_sell_after_next_trading_day(position.opened_at, event.timestamp):
                    continue
                price = event.prices.get(symbol)
                if price is None:
                    continue
                score = next((prediction.score for prediction in event.predictions if prediction.symbol == symbol), None)
                exit_decision = self.risk_engine.evaluate_exit(position, price, score)
                if exit_decision.allowed:
                    cash += position.qty * price
                    del positions[symbol]
                    trades += 1

        total_return = (cash - self.starting_cash) / self.starting_cash
        return {
            "total_return": total_return,
            "sharpe": 0.0,
            "max_drawdown_pct": 0.0,
            "trades": trades,
            "rule_violations": rule_violations,
        }
