import tempfile
import unittest
from pathlib import Path

from ironclad.config import ConfigError, load_config, validate_config, with_overrides
from ironclad.simple_yaml import parse_simple_yaml


class ConfigTests(unittest.TestCase):
    def test_load_default_config(self):
        config = load_config("configs/bot.yaml")
        self.assertEqual(config["environment"], "paper")
        self.assertEqual(config["data"]["feed"], "iex")
        self.assertEqual(config["universe"]["mode"], "sp500")
        self.assertEqual(config["universe"]["max_symbols"], 101)
        self.assertEqual(config["universe"]["watchlist"][0], "AAPL")

    def test_validate_rejects_live_environment(self):
        config = load_config("configs/bot.yaml")
        config["environment"] = "live"
        errors = validate_config(config)
        self.assertIn("environment must be 'paper' for v1", errors)

    def test_with_overrides_validates(self):
        config = load_config("configs/bot.yaml")
        updated = with_overrides(config, {"universe.mode": "sp500"})
        self.assertEqual(updated["universe"]["mode"], "sp500")

    def test_simple_yaml_parser(self):
        parsed = parse_simple_yaml(
            """
            environment: paper
            universe:
              mode: watchlist
              watchlist:
                - AAPL
                - MSFT
            """
        )
        self.assertEqual(parsed["universe"]["watchlist"], ["AAPL", "MSFT"])

    def test_load_invalid_config_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text("environment: live\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
