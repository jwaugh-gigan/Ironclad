import tempfile
import unittest
from pathlib import Path

from ironclad.data import ParquetStore
from ironclad.errors import MissingDependencyError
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


if __name__ == "__main__":
    unittest.main()
