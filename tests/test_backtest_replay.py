import unittest

from ironclad.backtest import HourlyReplayBacktester, ReplayEvent
from ironclad.config import load_config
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


if __name__ == "__main__":
    unittest.main()
