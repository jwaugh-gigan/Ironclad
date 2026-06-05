import unittest

from ironclad.config import load_config, with_overrides
from ironclad.errors import IroncladError, MissingDependencyError
from ironclad.features import build_features_from_parquet, build_hourly_feature_rows, build_latest_feature_rows
from ironclad.data import ParquetStore


class FeatureTests(unittest.TestCase):
    def test_build_hourly_features_with_label(self):
        rows = build_hourly_feature_rows(
            [
                {"symbol": "AAPL", "timestamp": "2026-01-02T14:00:00+00:00", "close": 100, "volume": 10},
                {"symbol": "AAPL", "timestamp": "2026-01-02T15:00:00+00:00", "close": 105, "volume": 20},
            ],
            [
                {"symbol": "AAPL", "timestamp": "2026-01-01T00:00:00+00:00", "close": 95, "volume": 900},
                {"symbol": "AAPL", "timestamp": "2026-01-02T00:00:00+00:00", "close": 99, "volume": 1000},
                {"symbol": "AAPL", "timestamp": "2026-01-05T00:00:00+00:00", "close": 110, "volume": 1000},
            ],
        )
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["hour_return"], 0.05)
        self.assertAlmostEqual(rows[0]["daily_close"], 95)
        self.assertAlmostEqual(rows[0]["label_next_close_return"], 110 / 105 - 1)

    def test_build_latest_features_without_future_label(self):
        rows = build_latest_feature_rows(
            [
                {"symbol": "AAPL", "timestamp": "2026-01-02T14:00:00+00:00", "close": 100, "volume": 10},
                {"symbol": "AAPL", "timestamp": "2026-01-02T15:00:00+00:00", "close": 105, "volume": 20},
                {"symbol": "MSFT", "timestamp": "2026-01-02T15:00:00+00:00", "close": 200, "volume": 20},
            ],
            [
                {"symbol": "AAPL", "timestamp": "2026-01-01T00:00:00+00:00", "close": 95, "volume": 900},
                {"symbol": "AAPL", "timestamp": "2026-01-02T00:00:00+00:00", "close": 99, "volume": 1000},
            ],
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["symbol"], "AAPL")
        self.assertNotIn("label_next_close_return", rows[0])
        self.assertAlmostEqual(rows[0]["hour_return"], 0.05)
        self.assertAlmostEqual(rows[0]["daily_close"], 95)

    def test_feature_pipeline_requires_bars(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            config = with_overrides(load_config("configs/bot.yaml"), {"data.parquet_root": tmp})
            with self.assertRaises(IroncladError):
                build_features_from_parquet(config)

    def test_feature_pipeline_writes_feature_parquet_when_dependencies_exist(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            config = with_overrides(load_config("configs/bot.yaml"), {"data.parquet_root": tmp})
            store = ParquetStore(tmp)
            try:
                store.write_records(
                    "bars",
                    [
                        {
                            "symbol": "AAPL",
                            "timestamp": "2026-01-01T00:00:00+00:00",
                            "open": 94,
                            "high": 96,
                            "low": 93,
                            "close": 95,
                            "volume": 900,
                            "timeframe": "1Day",
                        },
                        {
                            "symbol": "AAPL",
                            "timestamp": "2026-01-02T00:00:00+00:00",
                            "open": 99,
                            "high": 100,
                            "low": 98,
                            "close": 99,
                            "volume": 1000,
                            "timeframe": "1Day",
                        },
                        {
                            "symbol": "AAPL",
                            "timestamp": "2026-01-05T00:00:00+00:00",
                            "open": 102,
                            "high": 111,
                            "low": 101,
                            "close": 110,
                            "volume": 1100,
                            "timeframe": "1Day",
                        },
                    ],
                    partition="timeframe=1Day",
                )
                store.write_records(
                    "bars",
                    [
                        {
                            "symbol": "AAPL",
                            "timestamp": "2026-01-02T14:00:00+00:00",
                            "open": 99,
                            "high": 101,
                            "low": 98,
                            "close": 100,
                            "volume": 10,
                            "timeframe": "1Hour",
                        },
                        {
                            "symbol": "AAPL",
                            "timestamp": "2026-01-02T15:00:00+00:00",
                            "open": 100,
                            "high": 106,
                            "low": 99,
                            "close": 105,
                            "volume": 20,
                            "timeframe": "1Hour",
                        },
                    ],
                    partition="timeframe=1Hour",
                )
            except MissingDependencyError:
                return
            events = []
            result = build_features_from_parquet(
                config,
                progress_callback=lambda step, details: events.append((step, details)),
            )
            self.assertEqual(result["status"], "features_built")
            self.assertEqual(result["feature_rows"], 1)
            steps = [step for step, _ in events]
            self.assertIn("read_daily_finished", steps)
            self.assertIn("build_rows_progress", steps)
            self.assertIn("write_features_finished", steps)


if __name__ == "__main__":
    unittest.main()
