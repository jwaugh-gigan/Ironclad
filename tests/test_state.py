import tempfile
import unittest
from pathlib import Path

from ironclad.modeling.metadata import build_approval_metadata
from ironclad.state import StateStore


class StateStoreTests(unittest.TestCase):
    def test_kill_switch_and_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.sqlite")
            self.assertFalse(store.kill_switch_enabled())
            store.enable_kill_switch("test")
            self.assertTrue(store.kill_switch_enabled())
            status = store.status()
            self.assertEqual(status["kill_switch_reason"], "test")
            store.close()

    def test_model_approval_requires_passed_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.sqlite")
            store.register_model("fail", "fail.keras", {}, {"sharpe": 0}, False)
            self.assertFalse(store.approve_model("fail"))
            store.register_model("pass", "pass.keras", {}, {"sharpe": 1}, True)
            self.assertTrue(store.approve_model("pass"))
            self.assertEqual(store.get_approved_model()["run_id"], "pass")
            store.close()

    def test_order_and_position_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.sqlite")
            order_id = store.record_order("AAPL", "buy", "submitted", notional=1000)
            self.assertGreater(order_id, 0)
            self.assertEqual(store.count_buy_orders_for_day("2026-01-01"), 0)
            store.upsert_position("AAPL", 1, 200, opened_at="2026-01-02T15:00:00+00:00")
            self.assertEqual(store.list_positions()[0]["symbol"], "AAPL")
            store.close()

    def test_model_lookup_and_prediction_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.sqlite")
            store.register_model("run-1", "model.keras", {}, {"sharpe": 1}, True)
            self.assertEqual(store.get_model_run("run-1")["artifact_path"], "model.keras")
            self.assertEqual(store.get_latest_model_run()["run_id"], "run-1")
            store.record_prediction("run-1", "AAPL", 0.1, "2026-01-02T15:00:00+00:00")
            store.close()

    def test_model_approval_blocks_stale_metadata(self):
        config = _approval_config(["AAPL"], buy_threshold=0)
        feature_metadata = {
            "hash": "feature-v1",
            "target": "label_next_close_return",
            "feature_columns": ["close"],
            "rows": 10,
        }
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.sqlite")
            store.register_model(
                "run-1",
                "model.keras",
                config,
                {"sharpe": 1, "holdout_replay": 1},
                True,
                approval_metadata=build_approval_metadata(config, feature_metadata),
            )
            self.assertTrue(
                store.approve_model(
                    "run-1",
                    current_config=config,
                    current_feature_metadata=feature_metadata,
                )
            )
            self.assertFalse(
                store.approve_model(
                    "run-1",
                    current_config=_approval_config(["AAPL"], buy_threshold=0.2),
                    current_feature_metadata=feature_metadata,
                )
            )
            self.assertFalse(
                store.approve_model(
                    "run-1",
                    current_config=_approval_config(["MSFT"], buy_threshold=0),
                    current_feature_metadata=feature_metadata,
                )
            )
            stale_feature_metadata = {**feature_metadata, "hash": "feature-v2"}
            self.assertFalse(
                store.approve_model(
                    "run-1",
                    current_config=config,
                    current_feature_metadata=stale_feature_metadata,
                )
            )
            store.close()

    def test_reconciled_orders_fills_positions_and_account_snapshots_are_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.sqlite")
            first_id = store.upsert_order(
                "AAPL",
                "buy",
                "submitted",
                qty=1,
                client_order_id="client-1",
                submitted_at="2026-01-02T15:00:00+00:00",
            )
            second_id = store.upsert_order(
                "AAPL",
                "buy",
                "filled",
                qty=1,
                filled_qty=1,
                filled_avg_price=101,
                alpaca_order_id="alpaca-1",
                client_order_id="client-1",
                submitted_at="2026-01-02T15:00:00+00:00",
            )
            self.assertEqual(first_id, second_id)
            store.replace_order_fills(
                first_id,
                "AAPL",
                "buy",
                [{"qty": 1, "price": 101, "filled_at": "2026-01-02T15:01:00+00:00"}],
                alpaca_order_id="alpaca-1",
            )
            store.replace_order_fills(
                first_id,
                "AAPL",
                "buy",
                [{"qty": 1, "price": 101, "filled_at": "2026-01-02T15:01:00+00:00"}],
                alpaca_order_id="alpaca-1",
            )
            store.upsert_position("MSFT", 1, 200, opened_at="2026-01-01T15:00:00+00:00")
            store.sync_positions(
                [
                    {
                        "symbol": "AAPL",
                        "qty": 1,
                        "avg_entry_price": 101,
                        "market_value": 102,
                        "current_price": 102,
                        "unrealized_pl": 1,
                    }
                ]
            )
            store.record_account_snapshot(900, 1001, buying_power=800, snapshot_at="2026-01-02T21:00:00+00:00")
            self.assertEqual(len(store.list_orders_for_day("2026-01-02")), 1)
            self.assertEqual(store.list_orders_for_day("2026-01-02")[0]["alpaca_order_id"], "alpaca-1")
            self.assertEqual(len(store.list_fills_for_day("2026-01-02")), 1)
            self.assertEqual([position["symbol"] for position in store.list_positions()], ["AAPL"])
            self.assertEqual(len(store.list_account_snapshots_for_day("2026-01-02")), 1)
            store.close()


def _approval_config(symbols: list[str], buy_threshold: float) -> dict:
    return {
        "environment": "paper",
        "data": {"feed": "iex"},
        "universe": {
            "mode": "watchlist",
            "watchlist": symbols,
            "max_symbols": len(symbols),
            "filters": {},
        },
        "trading": {"buy_top_n": 1},
        "position_sizing": {"mode": "fixed", "default_order_notional": 100},
        "risk": {"max_open_positions": 5, "max_daily_buy_orders": 5},
        "model": {"module": "models.default_ranker", "buy_score_threshold": buy_threshold},
        "backtest": {"min_trades": 1},
    }


if __name__ == "__main__":
    unittest.main()
