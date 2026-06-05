import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ironclad.config import load_config, with_overrides
from ironclad.alpaca_io.market_data import Bar
from ironclad.data import ParquetStore, fetch_historical_data
from ironclad.errors import MissingDependencyError
from ironclad.modeling.metadata import feature_dataframe_metadata, sorted_labeled_feature_dataframe
from ironclad.modeling.trainer import _winsorize_label_outliers
from models.default_ranker import model_spec


class DataAndModelTests(unittest.TestCase):
    def test_parquet_store_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ParquetStore(tmp)
            self.assertEqual(store.table_path("features").name, "features")
            try:
                output = store.write_records("features", [{"symbol": "AAPL", "close": 1}])
            except MissingDependencyError:
                return
            self.assertTrue(Path(output).exists())

    def test_default_ranker_spec(self):
        spec = model_spec()
        self.assertEqual(spec["family"], "tabular_mlp")
        self.assertIn("build_model", spec["entrypoint"])

    def test_data_fetch_emits_progress_events(self):
        class FakeMarketDataAdapter:
            def get_stock_bars(self, symbols, timeframe, start, end):
                return [
                    Bar(
                        symbol=symbol,
                        timestamp="2026-01-02T14:00:00+00:00",
                        open=100,
                        high=101,
                        low=99,
                        close=100,
                        volume=1000,
                        timeframe=timeframe,
                    )
                    for symbol in symbols
                ]

        with tempfile.TemporaryDirectory() as tmp:
            config = with_overrides(
                load_config("configs/bot.yaml"),
                {"data.parquet_root": tmp, "universe.mode": "watchlist"},
            )
            events = []
            try:
                result = fetch_historical_data(
                    config,
                    "macbook",
                    FakeMarketDataAdapter(),
                    progress_callback=lambda step, details: events.append((step, details)),
                )
            except MissingDependencyError:
                return

        self.assertEqual(result["status"], "fetched")
        self.assertIn("universe_resolved", [step for step, _ in events])
        self.assertIn("fetch_hourly_finished", [step for step, _ in events])
        self.assertIn("write_hourly_finished", [step for step, _ in events])

    def test_label_outliers_are_winsorized_from_train_bounds(self):
        try:
            import pandas as pd  # type: ignore
        except ModuleNotFoundError:
            return

        train_df = pd.DataFrame({"label_next_close_return": [0.0, 0.01, 0.02, 10.0]})
        test_df = pd.DataFrame({"label_next_close_return": [-5.0, 0.03]})
        clipped_train, clipped_test, metadata = _winsorize_label_outliers(
            train_df,
            test_df,
            "label_next_close_return",
            {"enabled": True, "lower_quantile": 0.0, "upper_quantile": 0.75, "min_rows": 1},
        )
        self.assertEqual(metadata["train_clipped_rows"], 1)
        self.assertEqual(metadata["test_clipped_rows"], 1)
        self.assertLess(clipped_train["label_next_close_return"].max(), 10)
        self.assertGreater(clipped_test["label_next_close_return"].min(), -5)

    def test_model_replay_scores_only_recorded_holdout_rows(self):
        try:
            import pandas as pd  # type: ignore
        except ModuleNotFoundError:
            return

        from ironclad.backtest import model_replay

        with tempfile.TemporaryDirectory() as tmp:
            config = with_overrides(load_config("configs/bot.yaml"), {"data.parquet_root": tmp})
            rows = [
                {
                    "symbol": "AAPL",
                    "timestamp": "2026-01-02T15:00:00+00:00",
                    "close": 100,
                    "daily_close": 95,
                    "daily_volume": 100000,
                    "label_next_close_return": 0.01,
                },
                {
                    "symbol": "MSFT",
                    "timestamp": "2026-01-02T15:00:00+00:00",
                    "close": 200,
                    "daily_close": 190,
                    "daily_volume": 100000,
                    "label_next_close_return": 0.02,
                },
                {
                    "symbol": "AAPL",
                    "timestamp": "2026-01-05T15:00:00+00:00",
                    "close": 101,
                    "daily_close": 99,
                    "daily_volume": 100000,
                    "label_next_close_return": 0.03,
                },
            ]
            try:
                ParquetStore(tmp).write_records("features", rows)
            except MissingDependencyError:
                return
            dataframe = sorted_labeled_feature_dataframe(
                pd.DataFrame(rows),
                target="label_next_close_return",
            )
            feature_columns = ["close", "daily_close", "daily_volume"]
            artifact_dir = Path(tmp) / "registry" / "run-1"
            artifact_dir.mkdir(parents=True)
            artifact_path = artifact_dir / "model.keras"
            (artifact_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "feature_columns": feature_columns,
                        "feature_metadata": feature_dataframe_metadata(
                            dataframe,
                            feature_columns,
                            target="label_next_close_return",
                        ),
                        "data_split": {"split_index": 2, "holdout_rows": 1},
                    }
                ),
                encoding="utf-8",
            )
            captured = {}

            def fake_score_rows(model_run, scored_rows):
                captured["rows"] = scored_rows
                return [0.2 for _ in scored_rows]

            with patch.object(model_replay, "score_feature_rows", fake_score_rows):
                metrics = model_replay.run_model_replay(
                    config,
                    {"run_id": "run-1", "artifact_path": str(artifact_path)},
                )

            self.assertEqual([row["timestamp"] for row in captured["rows"]], ["2026-01-05T15:00:00+00:00"])
            self.assertEqual(metrics["holdout_rows"], 1)


if __name__ == "__main__":
    unittest.main()
