import os
import tempfile
import unittest
from pathlib import Path

from ironclad.env import get_alpaca_env, load_env


class EnvTests(unittest.TestCase):
    def test_load_env_sets_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(
                "APCA_API_KEY_ID=test_key\nAPCA_API_SECRET_KEY=test_secret\nIRONCLAD_ENV=paper\n",
                encoding="utf-8",
            )
            loaded = load_env(path, override=True)
            self.assertEqual(loaded["APCA_API_KEY_ID"], "test_key")
            self.assertEqual(os.environ["APCA_API_SECRET_KEY"], "test_secret")
            self.assertEqual(get_alpaca_env().environment, "paper")


if __name__ == "__main__":
    unittest.main()
