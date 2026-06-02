"""Backtest approval gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: list[str]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "reasons": self.reasons, "metrics": self.metrics}


class BacktestGate:
    def __init__(
        self,
        min_trades: int,
        min_sharpe: float,
        max_drawdown_pct: float,
        require_positive_return: bool = True,
    ):
        self.min_trades = min_trades
        self.min_sharpe = min_sharpe
        self.max_drawdown_pct = max_drawdown_pct
        self.require_positive_return = require_positive_return

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "BacktestGate":
        backtest = config.get("backtest", {})
        return cls(
            min_trades=int(backtest.get("min_trades", 20)),
            min_sharpe=float(backtest.get("min_sharpe", 0.25)),
            max_drawdown_pct=float(backtest.get("max_drawdown_pct", 20)),
            require_positive_return=bool(backtest.get("require_positive_return", True)),
        )

    def evaluate(self, metrics: dict[str, Any]) -> GateResult:
        reasons: list[str] = []
        if self.require_positive_return and float(metrics.get("total_return", 0)) <= 0:
            reasons.append("total_return_not_positive")
        if float(metrics.get("sharpe", 0)) < self.min_sharpe:
            reasons.append("sharpe_below_threshold")
        if float(metrics.get("max_drawdown_pct", 100)) > self.max_drawdown_pct:
            reasons.append("max_drawdown_exceeded")
        if int(metrics.get("trades", 0)) < self.min_trades:
            reasons.append("min_trades_not_met")
        if int(metrics.get("rule_violations", 0)) > 0:
            reasons.append("trading_rule_violations")
        return GateResult(passed=not reasons, reasons=reasons, metrics=metrics)
