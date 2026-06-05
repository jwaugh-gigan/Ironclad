import csv
import tempfile
import unittest
from pathlib import Path

from ironclad.config import load_config, with_overrides
from ironclad.reporting import generate_daily_report
from ironclad.state import StateStore


class ReportingTests(unittest.TestCase):
    def test_daily_report_reconciles_and_writes_markdown_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = with_overrides(
                load_config("configs/bot.yaml"),
                {
                    "state.database_path": str(Path(tmp) / "state.sqlite"),
                    "reports.root": str(Path(tmp) / "reports"),
                },
            )
            store = StateStore(config["state"]["database_path"])
            store.register_model("run-1", "model.keras", config, {"sharpe": 1}, True)
            store.approve_model("run-1")
            store.record_prediction("run-1", "AAPL", 0.2, "2026-01-02T15:00:00+00:00")
            store.record_risk_decision("AAPL", "buy", True, "buy_order_allowed", {"score": 0.2})
            result = generate_daily_report(config, store, "2026-01-02", trading_adapter=FakeTradingAdapter())
            markdown = Path(result["outputs"]["markdown"])
            csv_path = Path(result["outputs"]["csv"])
            self.assertTrue(markdown.exists())
            self.assertTrue(csv_path.exists())
            text = markdown.read_text(encoding="utf-8")
            self.assertIn("## Summary", text)
            self.assertIn("## Model Signals", text)
            self.assertIn("## Orders", text)
            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertIn("summary", {row["row_type"] for row in rows})
            self.assertIn("fill", {row["row_type"] for row in rows})
            self.assertEqual(result["reconciliation"]["status"], "reconciled")
            store.close()

    def test_daily_report_includes_decision_outcomes_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = with_overrides(
                load_config("configs/bot.yaml"),
                {
                    "state.database_path": str(Path(tmp) / "state.sqlite"),
                    "reports.root": str(Path(tmp) / "reports"),
                },
            )
            store = StateStore(config["state"]["database_path"])
            store.register_model("run-1", "model.keras", config, {"sharpe": 1}, True)
            store.approve_model("run-1")
            decision_time = "2026-01-02T15:00:00+00:00"
            for rank, symbol, score, price in ((1, "AAPL", 0.9, 100), (2, "GOOG", 0.5, 200), (3, "MSFT", 0.1, 300)):
                store.record_prediction("run-1", symbol, score, decision_time)
                decision_id = store.record_decision(
                    f"{decision_time}:{symbol}",
                    "run-1",
                    symbol,
                    decision_time,
                    score,
                    rank=rank,
                    price=price,
                    phase="buy",
                    action_candidate="buy",
                    risk_context={"score": score},
                )
                if symbol == "AAPL":
                    store.upsert_decision_outcome(
                        decision_id,
                        next_close_return=0.05,
                        fill_status="filled",
                        slippage=100,
                        fill_latency_minutes=2,
                        realized_exit_pnl=5,
                    )
                if symbol == "GOOG":
                    store.upsert_decision_outcome(
                        decision_id,
                        next_close_return=-0.02,
                        fill_status="filled",
                        slippage=-25,
                        fill_latency_minutes=3,
                        realized_exit_pnl=-2,
                    )
            store.record_risk_decision("AAPL", "buy", True, "buy_order_allowed", {"score": 0.9}, created_at=decision_time)
            store.record_risk_decision("MSFT", "buy", False, "max_daily_buy_orders", {"score": 0.1}, created_at=decision_time)
            order_id = store.upsert_order(
                "AAPL",
                "buy",
                "filled",
                qty=1,
                notional=101,
                alpaca_order_id="alpaca-aapl",
                submitted_at=decision_time,
                filled_qty=1,
                filled_avg_price=101,
            )
            store.replace_order_fills(
                order_id,
                "AAPL",
                "buy",
                [{"qty": 1, "price": 101, "filled_at": "2026-01-02T15:02:00+00:00"}],
                alpaca_order_id="alpaca-aapl",
            )
            store.record_account_snapshot(1000, 1000, snapshot_at="2026-01-02T14:00:00+00:00")
            store.record_account_snapshot(900, 900, snapshot_at="2026-01-02T15:00:00+00:00")
            store.record_account_snapshot(950, 950, snapshot_at="2026-01-02T16:00:00+00:00")

            result = generate_daily_report(config, store, "2026-01-02")
            markdown = Path(result["outputs"]["markdown"])
            csv_path = Path(result["outputs"]["csv"])
            text = markdown.read_text(encoding="utf-8")
            self.assertIn("## Report Metrics", text)
            self.assertIn("## Top-K Outcomes", text)
            self.assertIn("## Per-Symbol Metrics", text)
            self.assertIn("## Decision Outcomes", text)
            self.assertIn("50.00%", text)
            self.assertEqual(result["counts"]["decisions"], 3)
            self.assertEqual(result["counts"]["decision_outcomes"], 2)
            self.assertEqual(result["counts"]["blocked_decisions"], 1)
            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            row_types = {row["row_type"] for row in rows}
            self.assertIn("decision", row_types)
            self.assertIn("decision_outcome", row_types)
            self.assertIn("metric", row_types)
            self.assertIn("top_k_metric", row_types)
            self.assertIn("per_symbol_metric", row_types)
            self.assertIn("blocked_count", row_types)
            hit_rate_rows = [row for row in rows if row["metric_name"] == "hit_rate_pct" and row["row_type"] == "metric"]
            self.assertEqual(hit_rate_rows[0]["metric_value"], "50.0")
            store.close()


class FakeTradingAdapter:
    def get_account(self):
        return {"cash": "99000", "equity": "100100", "buying_power": "99000", "portfolio_value": "100100"}

    def get_portfolio_history(self, **kwargs):
        return {"timestamp": [1], "equity": [100100]}

    def list_orders(self, **kwargs):
        return [
            {
                "id": "alpaca-1",
                "client_order_id": "client-1",
                "symbol": "AAPL",
                "side": "buy",
                "status": "filled",
                "qty": "1",
                "notional": "101",
                "filled_qty": "1",
                "filled_avg_price": "101",
                "submitted_at": "2026-01-02T15:00:00+00:00",
                "filled_at": "2026-01-02T15:01:00+00:00",
            }
        ]

    def list_positions(self):
        return [
            {
                "symbol": "AAPL",
                "qty": "1",
                "avg_entry_price": "101",
                "market_value": "102",
                "current_price": "102",
                "unrealized_pl": "1",
            }
        ]


if __name__ == "__main__":
    unittest.main()
