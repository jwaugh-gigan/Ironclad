"""Demonstrates Ironclad module APIs without placing real orders."""

from __future__ import annotations

from tempfile import TemporaryDirectory

from ironclad.backtest import BacktestGate
from ironclad.config import load_config
from ironclad.features import build_hourly_feature_rows
from ironclad.risk import AccountSnapshot, OrderProposal, RiskEngine
from ironclad.state import StateStore
from ironclad.trading import Prediction, build_buy_proposals
from ironclad.universe import Asset, filter_assets


def run_demo() -> None:
    config = load_config("configs/bot.yaml")
    with TemporaryDirectory() as tmp:
        store = StateStore(f"{tmp}/state.sqlite")
        store.register_model("demo-run", "models/registry/demo.keras", config, {"sharpe": 0.5}, True)
        store.approve_model("demo-run")
        print("state:", store.status())
        store.close()

    risk = RiskEngine(config)
    decision = risk.evaluate_order(
        OrderProposal(symbol="AAPL", side="buy", notional=1000, price=200),
        AccountSnapshot(cash=50000, equity=100000),
        [],
        market_stats={"price": 200, "avg_dollar_volume": 50000000},
    )
    print("risk:", decision)

    proposals = build_buy_proposals(
        [Prediction("AAPL", 0.04, 200), Prediction("MSFT", 0.02, 400)],
        default_notional=1000,
        top_n=1,
    )
    print("proposals:", proposals)

    assets = filter_assets(
        [Asset("AAPL", exchange="NASDAQ"), Asset("OTC1", exchange="OTC")],
        include_otc=False,
    )
    print("universe:", [asset.symbol for asset in assets])

    rows = build_hourly_feature_rows(
        [
            {"symbol": "AAPL", "timestamp": "2026-01-02T14:00:00+00:00", "close": 100, "volume": 10},
            {"symbol": "AAPL", "timestamp": "2026-01-02T15:00:00+00:00", "close": 101, "volume": 12},
        ],
        [
            {"symbol": "AAPL", "timestamp": "2026-01-02T00:00:00+00:00", "close": 99, "volume": 1000},
            {"symbol": "AAPL", "timestamp": "2026-01-05T00:00:00+00:00", "close": 103, "volume": 1100},
        ],
    )
    print("features:", rows)

    gate = BacktestGate.from_config(config)
    print("gate:", gate.evaluate({"total_return": 0.02, "sharpe": 0.4, "max_drawdown_pct": 8, "trades": 30}).to_dict())


if __name__ == "__main__":
    run_demo()
