import unittest

from ironclad.alpaca_io.clients import AlpacaCredentials
from ironclad.alpaca_io.market_data import _feed, _market_data_error
from ironclad.errors import PaperTradingSafetyError


class AlpacaTests(unittest.TestCase):
    def test_paper_credentials_are_required(self):
        creds = AlpacaCredentials("key", "secret", "https://api.alpaca.markets", "live")
        with self.assertRaises(PaperTradingSafetyError):
            creds.require_paper()

    def test_paper_credentials_pass(self):
        creds = AlpacaCredentials("key", "secret", "https://paper-api.alpaca.markets", "paper")
        creds.require_paper()

    def test_market_data_feed_normalization(self):
        class FakeFeed:
            IEX = "iex-feed"
            SIP = "sip-feed"
            OTC = "otc-feed"

        self.assertEqual(_feed("iex", FakeFeed), "iex-feed")
        self.assertEqual(_feed("sip", FakeFeed), "sip-feed")

    def test_recent_sip_error_gets_clear_message(self):
        error = _market_data_error(
            Exception('{"message":"subscription does not permit querying recent SIP data"}'),
            "sip",
        )
        self.assertIn("Set data.feed: iex", str(error))


if __name__ == "__main__":
    unittest.main()
