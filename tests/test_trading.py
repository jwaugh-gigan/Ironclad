import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from ironclad.alpaca_io.market_data import Bar
from ironclad.alpaca_io.trading import SubmittedOrder
from ironclad.config import load_config, with_overrides
from ironclad.risk import AccountSnapshot
from ironclad.state import StateStore
from ironclad.trading import (
    Prediction,
    TradingRuntime,
    build_buy_proposals,
    build_fully_invested_buy_proposals,
    sell_eligibility,
)
from ironclad.trading.runtime import _client_order_id, _format_loop_result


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

    def test_fully_invested_proposals_allocate_available_cash(self):
        config = with_overrides(
            load_config("configs/bot.yaml"),
            {
                "position_sizing.mode": "fully_invested",
                "position_sizing.target_cash_reserve_pct": 0,
                "position_sizing.max_new_positions_per_pass": 3,
                "position_sizing.min_order_notional": 25,
                "position_sizing.max_order_notional": 100000,
                "risk.max_single_position_exposure_pct": 100,
                "risk.max_gross_exposure_pct": 100,
                "model.buy_score_threshold": 0,
            },
        )
        proposals = build_fully_invested_buy_proposals(
            [Prediction("AAPL", 0.3, 100), Prediction("MSFT", 0.2, 100), Prediction("NVDA", 0.1, 100)],
            AccountSnapshot(cash=9000, equity=9000),
            [],
            config,
        )
        self.assertEqual([proposal.symbol for proposal in proposals], ["AAPL", "MSFT", "NVDA"])
        self.assertAlmostEqual(sum(proposal.notional for proposal in proposals), 9000, delta=0.02)

    def test_same_day_sell_block_and_next_trading_day_allow(self):
        self.assertFalse(sell_eligibility("2026-01-02T15:00:00+00:00", "2026-01-02T20:00:00+00:00"))
        self.assertTrue(sell_eligibility("2026-01-02T15:00:00+00:00", "2026-01-05T15:00:00+00:00"))

    def test_client_order_id_is_deterministic_and_bounded(self):
        first = _client_order_id("AAPL", "buy", "2026-01-05T15:00:00+00:00", notional=1000)
        second = _client_order_id("AAPL", "buy", "2026-01-05T15:00:00+00:00", notional=1000.0)
        sell = _client_order_id("AAPL", "sell", "2026-01-05T15:00:00+00:00", qty=1)
        self.assertEqual(first, second)
        self.assertNotEqual(first, sell)
        self.assertLessEqual(len(first), 48)

    def test_loop_result_output_is_pretty_printed(self):
        output = _format_loop_result({"status": "dry_run", "predictions": [{"symbol": "AAPL", "score": 0.1}]})
        self.assertIn('\n  "predictions": [\n', output)
        self.assertTrue(output.endswith("\n\n"))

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
        config = with_overrides(load_config("configs/bot.yaml"), {"trading.buy_top_n": 1})
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.sqlite")
            store.register_model("run-1", "model.keras", config, {"sharpe": 1}, True)
            store.approve_model("run-1")
            runtime = TradingRuntime(
                config,
                store,
                market_data_adapter=FakeMarketData(),
                score_rows=fake_scores,
                now=market_hours_now,
            )
            result = runtime.run_once(dry_run=True)
            self.assertEqual(result["status"], "dry_run")
            self.assertEqual(result["approved_model"], "run-1")
            self.assertEqual(result["buy_orders"][0]["status"], "would_submit")
            self.assertEqual(result["buy_orders"][0]["symbol"], "AAPL")
            store.close()

    def test_runtime_submits_paper_buy_order(self):
        config = with_overrides(load_config("configs/bot.yaml"), {"trading.buy_top_n": 1})
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.sqlite")
            store.register_model("run-1", "model.keras", config, {"sharpe": 1}, True)
            store.approve_model("run-1")
            adapter = FakeTradingAdapter()
            runtime = TradingRuntime(
                config,
                store,
                trading_adapter=adapter,
                market_data_adapter=FakeMarketData(),
                score_rows=fake_scores,
                now=market_hours_now,
            )
            result = runtime.run_once(dry_run=False, phase="buy")
            self.assertEqual(result["status"], "submitted")
            self.assertEqual(result["reconciliation"]["status"], "reconciled")
            self.assertEqual(len(adapter.orders), 1)
            self.assertEqual(adapter.orders[0]["symbol"], "AAPL")
            self.assertLess(adapter.events.index(("list_orders", "all")), adapter.events.index(("submit", "AAPL", "buy")))
            self.assertEqual(result["buy_orders"][0]["client_order_id"], adapter.orders[0]["client_order_id"])
            self.assertTrue(adapter.orders[0]["client_order_id"].startswith("ic-20260105-b-AAPL-"))
            self.assertEqual(store.list_positions(), [])
            store.close()

    def test_runtime_skips_duplicate_open_buy_order(self):
        config = with_overrides(load_config("configs/bot.yaml"), {"trading.buy_top_n": 1})
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.sqlite")
            store.register_model("run-1", "model.keras", config, {"sharpe": 1}, True)
            store.approve_model("run-1")
            adapter = FakeTradingAdapter(
                open_orders=[
                    {
                        "id": "open-1",
                        "client_order_id": "client-open-1",
                        "symbol": "AAPL",
                        "side": "buy",
                        "status": "accepted",
                        "notional": "1000",
                        "submitted_at": "2026-01-05T14:59:00+00:00",
                    }
                ]
            )
            runtime = TradingRuntime(
                config,
                store,
                trading_adapter=adapter,
                market_data_adapter=FakeMarketData(),
                score_rows=fake_scores,
                now=market_hours_now,
            )
            result = runtime.run_once(dry_run=False, phase="buy")
            self.assertEqual(result["buy_orders"][0]["status"], "skipped")
            self.assertEqual(result["buy_orders"][0]["reason"], "duplicate_open_order")
            self.assertEqual(adapter.orders, [])
            store.close()

    def test_runtime_fully_invested_tops_up_existing_position(self):
        config = with_overrides(
            load_config("configs/bot.yaml"),
            {
                "position_sizing.mode": "fully_invested",
                "position_sizing.max_new_positions_per_pass": 1,
                "position_sizing.rebalance_existing_positions": True,
                "risk.max_single_position_exposure_pct": 100,
                "risk.max_gross_exposure_pct": 100,
                "risk.max_daily_buy_orders": 10,
                "model.buy_score_threshold": 0,
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.sqlite")
            store.register_model("run-1", "model.keras", config, {"sharpe": 1}, True)
            store.approve_model("run-1")
            adapter = FakeTradingAdapter(positions=[{"symbol": "AAPL", "qty": 1, "avg_entry_price": 100}])
            runtime = TradingRuntime(
                config,
                store,
                trading_adapter=adapter,
                market_data_adapter=FakeMarketData(),
                score_rows=fake_scores,
                now=market_hours_now,
            )
            result = runtime.run_once(dry_run=False, phase="buy")
            self.assertEqual(result["buy_orders"][0]["symbol"], "AAPL")
            self.assertNotEqual(result["buy_orders"][0]["status"], "skipped")
            self.assertEqual(adapter.orders[0]["symbol"], "AAPL")
            store.close()


class FakeMarketData:
    def get_stock_bars(self, symbols, timeframe, start, end):
        records = []
        for symbol in symbols:
            if timeframe == "1Day":
                records.append(
                    Bar(
                        symbol=symbol,
                        timestamp="2026-01-02T00:00:00+00:00",
                        open=97,
                        high=101,
                        low=96,
                        close=99,
                        volume=180000,
                        timeframe=timeframe,
                    )
                )
                records.append(
                    Bar(
                        symbol=symbol,
                        timestamp="2026-01-02T00:00:00+00:00",
                        open=99,
                        high=102,
                        low=98,
                        close=100,
                        volume=200000,
                        timeframe=timeframe,
                    )
                )
            else:
                records.append(
                    Bar(
                        symbol=symbol,
                        timestamp="2026-01-05T14:00:00+00:00",
                        open=99,
                        high=101,
                        low=98,
                        close=100,
                        volume=10000,
                        timeframe=timeframe,
                    )
                )
                records.append(
                    Bar(
                        symbol=symbol,
                        timestamp="2026-01-05T15:00:00+00:00",
                        open=100,
                        high=102,
                        low=99,
                        close=101,
                        volume=20000,
                        timeframe=timeframe,
                    )
                )
        return records


class FakeTradingAdapter:
    def __init__(self, positions=None, open_orders=None, historical_orders=None, order_status="submitted"):
        self.orders = []
        self.positions = positions or []
        self.open_orders = open_orders or []
        self.historical_orders = historical_orders or []
        self.order_status = order_status
        self.events = []

    def get_account(self):
        self.events.append(("get_account",))
        return {"cash": 100000, "equity": 100000}

    def get_portfolio_history(self, **kwargs):
        self.events.append(("get_portfolio_history",))
        return {"timestamp": [], "equity": []}

    def list_orders(self, status="all", **kwargs):
        self.events.append(("list_orders", status))
        if status == "open":
            return list(self.open_orders)
        return [*self.historical_orders, *self.open_orders]

    def list_positions(self):
        self.events.append(("list_positions",))
        return self.positions

    def submit_market_order(self, symbol, side, notional=None, qty=None, client_order_id=None):
        self.events.append(("submit", symbol, side))
        alpaca_order_id = f"order-{len(self.orders) + 1}"
        self.orders.append(
            {
                "symbol": symbol,
                "side": side,
                "notional": notional,
                "qty": qty,
                "client_order_id": client_order_id,
                "alpaca_order_id": alpaca_order_id,
            }
        )
        return SubmittedOrder(
            symbol=symbol,
            side=side,
            status=self.order_status,
            alpaca_order_id=alpaca_order_id,
            client_order_id=client_order_id,
            raw={"client_order_id": client_order_id},
        )


def fake_scores(model_run, rows):
    return [0.2 if row["symbol"] == "AAPL" else -0.1 for row in rows]


def market_hours_now():
    return datetime(2026, 1, 5, 15, 0, tzinfo=timezone.utc)


if __name__ == "__main__":
    unittest.main()
