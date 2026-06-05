import unittest

from ironclad.backtest import BacktestGate
from ironclad.config import load_config


class BacktestGateTests(unittest.TestCase):
    def test_gate_passes_balanced_metrics(self):
        gate = BacktestGate.from_config(load_config("configs/bot.yaml"))
        result = gate.evaluate({"total_return": 0.01, "sharpe": 0.3, "max_drawdown_pct": 10, "trades": 25})
        self.assertTrue(result.passed)

    def test_gate_fails_rule_violations(self):
        gate = BacktestGate.from_config(load_config("configs/bot.yaml"))
        result = gate.evaluate(
            {"total_return": 0.01, "sharpe": 1, "max_drawdown_pct": 1, "trades": 100, "rule_violations": 1}
        )
        self.assertFalse(result.passed)
        self.assertIn("trading_rule_violations", result.reasons)

    def test_gate_allows_risk_blocks(self):
        gate = BacktestGate.from_config(load_config("configs/bot.yaml"))
        result = gate.evaluate(
            {
                "total_return": 0.01,
                "sharpe": 1,
                "max_drawdown_pct": 1,
                "trades": 100,
                "rule_violations": 0,
                "risk_blocks": 25,
            }
        )
        self.assertTrue(result.passed)


if __name__ == "__main__":
    unittest.main()
