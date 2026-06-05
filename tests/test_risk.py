import unittest
from datetime import datetime, timezone

from ironclad.config import load_config
from ironclad.risk import AccountSnapshot, OrderProposal, PositionSnapshot, RiskEngine


class RiskTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config("configs/bot.yaml")
        self.engine = RiskEngine(self.config)

    def test_allows_balanced_buy(self):
        decision = self.engine.evaluate_order(
            OrderProposal("AAPL", "buy", notional=1000, price=200),
            AccountSnapshot(cash=50000, equity=100000),
            [],
            market_stats={"price": 200, "avg_dollar_volume": 50000000},
        )
        self.assertTrue(decision.allowed)

    def test_blocks_excess_single_position(self):
        decision = self.engine.evaluate_order(
            OrderProposal("AAPL", "buy", notional=20000, price=200),
            AccountSnapshot(cash=50000, equity=100000),
            [],
            market_stats={"price": 200, "avg_dollar_volume": 50000000},
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "max_single_position_exposure_exceeded")

    def test_blocks_top_up_that_exceeds_single_position_cap(self):
        decision = self.engine.evaluate_order(
            OrderProposal("AAPL", "buy", notional=2000, price=200),
            AccountSnapshot(cash=50000, equity=100000),
            [PositionSnapshot("AAPL", qty=45, avg_entry_price=200, opened_at="2026-01-01T15:00:00+00:00")],
            market_stats={"price": 200, "avg_dollar_volume": 50000000},
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "max_single_position_exposure_exceeded")

    def test_blocks_low_liquidity(self):
        decision = self.engine.evaluate_order(
            OrderProposal("AAPL", "buy", notional=1000, price=200),
            AccountSnapshot(cash=50000, equity=100000),
            [],
            market_stats={"price": 200, "avg_dollar_volume": 1},
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "below_min_avg_dollar_volume")

    def test_exit_stop_loss(self):
        decision = self.engine.evaluate_exit(
            PositionSnapshot("AAPL", qty=1, avg_entry_price=100, opened_at="2026-01-01T15:00:00+00:00"),
            current_price=94,
            model_score=1,
            now=datetime(2026, 1, 2, tzinfo=timezone.utc),
        )
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.reason, "stop_loss_triggered")


if __name__ == "__main__":
    unittest.main()
