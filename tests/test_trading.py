import tempfile
import unittest
from pathlib import Path

from ironclad.config import load_config
from ironclad.state import StateStore
from ironclad.trading import Prediction, TradingRuntime, build_buy_proposals, sell_eligibility


class TradingTests(unittest.TestCase):
    def test_build_buy_proposals_ranks_and_caps(self):
        proposals = build_buy_proposals(
            [Prediction("LOW", 0.01, 10), Prediction("HIGH", 0.1, 10)],
            default_notional=1000,
            top_n=1,
            max_notional=1050,
        )
        self.assertEqual(proposals[0].symbol, "HIGH")
        self.assertEqual(proposals[0].notional, 1050)

    def test_same_day_sell_block_and_next_trading_day_allow(self):
        self.assertFalse(sell_eligibility("2026-01-02T15:00:00+00:00", "2026-01-02T20:00:00+00:00"))
        self.assertTrue(sell_eligibility("2026-01-02T15:00:00+00:00", "2026-01-05T15:00:00+00:00"))

    def test_runtime_blocks_without_model_and_with_kill_switch(self):
        config = load_config("configs/bot.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.sqlite")
            runtime = TradingRuntime(config, store)
            self.assertEqual(runtime.run_once(dry_run=True)["reason"], "no_approved_model")
            store.enable_kill_switch("test")
            self.assertEqual(runtime.run_once(dry_run=True)["reason"], "kill_switch_enabled")
            store.close()

    def test_runtime_dry_run_with_approved_model(self):
        config = load_config("configs/bot.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.sqlite")
            store.register_model("run-1", "model.keras", config, {"sharpe": 1}, True)
            store.approve_model("run-1")
            runtime = TradingRuntime(config, store)
            result = runtime.run_once(dry_run=True)
            self.assertEqual(result["status"], "dry_run")
            self.assertEqual(result["approved_model"], "run-1")
            store.close()


if __name__ == "__main__":
    unittest.main()
