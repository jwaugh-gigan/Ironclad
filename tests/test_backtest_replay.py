import unittest

from ironclad.backtest import HourlyReplayBacktester, ReplayEvent
from ironclad.config import load_config, with_overrides
from ironclad.trading import Prediction


class BacktestReplayTests(unittest.TestCase):
    def test_replay_blocks_same_day_sell_and_sells_next_trading_day(self):
        config = load_config("configs/bot.yaml")
        backtester = HourlyReplayBacktester(config)
        metrics = backtester.run(
            [
                ReplayEvent(
                    timestamp="2026-01-02T15:00:00+00:00",
                    predictions=[Prediction("AAPL", 0.04, 100)],
                    prices={"AAPL": 100},
                ),
                ReplayEvent(
                    timestamp="2026-01-02T20:00:00+00:00",
                    predictions=[Prediction("AAPL", -1.0, 94)],
                    prices={"AAPL": 94},
                ),
                ReplayEvent(
                    timestamp="2026-01-05T15:00:00+00:00",
                    predictions=[Prediction("AAPL", -1.0, 112)],
                    prices={"AAPL": 112},
                ),
            ]
        )
        self.assertEqual(metrics["trades"], 2)
        self.assertGreater(metrics["total_return"], 0)

    def test_replay_uses_fully_invested_proposals(self):
        config = with_overrides(
            load_config("configs/bot.yaml"),
            {
                "position_sizing.mode": "fully_invested",
                "position_sizing.max_new_positions_per_pass": 2,
                "position_sizing.min_order_notional": 25,
                "position_sizing.max_order_notional": 100000,
                "risk.max_single_position_exposure_pct": 100,
                "risk.max_gross_exposure_pct": 100,
                "risk.max_daily_buy_orders": 10,
                "model.buy_score_threshold": 0,
                "model.hold_score_threshold": -1,
            },
        )
        metrics = HourlyReplayBacktester(config, starting_cash=1000).run(
            [
                ReplayEvent(
                    timestamp="2026-01-02T15:00:00+00:00",
                    predictions=[Prediction("AAPL", 0.3, 100), Prediction("MSFT", 0.2, 100)],
                    prices={"AAPL": 100, "MSFT": 100},
                ),
            ]
        )
        self.assertEqual(metrics["trades"], 2)

    def test_replay_uses_liquidity_stats_for_risk(self):
        config = with_overrides(
            load_config("configs/bot.yaml"),
            {
                "position_sizing.mode": "fixed",
                "position_sizing.default_order_notional": 100,
                "universe.filters.min_avg_dollar_volume": 5000,
                "risk.max_daily_buy_orders": 10,
                "model.buy_score_threshold": 0,
            },
        )
        metrics = HourlyReplayBacktester(config, starting_cash=1000).run(
            [
                ReplayEvent(
                    timestamp="2026-01-02T15:00:00+00:00",
                    predictions=[Prediction("AAPL", 0.3, 100)],
                    prices={"AAPL": 100},
                    market_stats={"AAPL": {"price": 100, "avg_dollar_volume": 1000}},
                ),
            ]
        )
        self.assertEqual(metrics["trades"], 0)
        self.assertEqual(metrics["rule_violations"], 0)
        self.assertEqual(metrics["risk_blocks"], 1)
        self.assertEqual(metrics["risk_blocks_by_reason"], {"below_min_avg_dollar_volume": 1})


if __name__ == "__main__":
    unittest.main()
