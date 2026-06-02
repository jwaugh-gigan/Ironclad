import unittest

from ironclad.config import load_config, with_overrides
from ironclad.universe import Asset, UniverseService, filter_assets


class FakeAdapter:
    def list_assets(self):
        class FakeAsset:
            def __init__(self, symbol, status="active", tradable=True, exchange="NASDAQ", attributes=()):
                self.symbol = symbol
                self.status = status
                self.tradable = tradable
                self.exchange = exchange
                self.asset_class = "us_equity"
                self.attributes = attributes
                self.fractionable = True

        return [
            FakeAsset("AAPL"),
            FakeAsset("OTC1", exchange="OTC"),
            FakeAsset("ETF1", attributes=("etf",)),
            FakeAsset("HALT", tradable=False),
        ]


class UniverseTests(unittest.TestCase):
    def test_watchlist_resolution(self):
        config = load_config("configs/bot.yaml")
        symbols = UniverseService(config).resolve_without_remote()
        self.assertIn("AAPL", symbols)

    def test_sp500_resolution_uses_local_file(self):
        config = with_overrides(load_config("configs/bot.yaml"), {"universe.mode": "sp500"})
        symbols = UniverseService(config).resolve_without_remote()
        self.assertIn("MSFT", symbols)

    def test_full_market_filters_assets(self):
        config = with_overrides(load_config("configs/bot.yaml"), {"universe.mode": "full_market"})
        symbols = UniverseService(config, trading_adapter=FakeAdapter()).resolve(
            market_stats={"AAPL": {"price": 200, "avg_dollar_volume": 100000000}}
        )
        self.assertEqual(symbols, ["AAPL"])

    def test_filter_assets_liquidity(self):
        assets = [Asset("LOWVOL", exchange="NYSE"), Asset("AAPL", exchange="NASDAQ")]
        filtered = filter_assets(
            assets,
            min_price=5,
            min_avg_dollar_volume=1000,
            market_stats={
                "LOWVOL": {"price": 10, "avg_dollar_volume": 10},
                "AAPL": {"price": 200, "avg_dollar_volume": 1000000},
            },
        )
        self.assertEqual([asset.symbol for asset in filtered], ["AAPL"])


if __name__ == "__main__":
    unittest.main()
