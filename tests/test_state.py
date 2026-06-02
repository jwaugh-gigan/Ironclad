import tempfile
import unittest
from pathlib import Path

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
            store.upsert_position("AAPL", 1, 200, opened_at="2026-01-02T15:00:00+00:00")
            self.assertEqual(store.list_positions()[0]["symbol"], "AAPL")
            store.close()


if __name__ == "__main__":
    unittest.main()
