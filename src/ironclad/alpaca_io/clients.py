"""Alpaca client factory and paper-only guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..env import AlpacaEnv, get_alpaca_env
from ..errors import MissingDependencyError, PaperTradingSafetyError


@dataclass(frozen=True)
class AlpacaCredentials:
    api_key_id: str
    api_secret_key: str
    base_url: str
    environment: str = "paper"

    @classmethod
    def from_env(cls) -> "AlpacaCredentials":
        env = get_alpaca_env()
        return cls(
            api_key_id=env.api_key_id,
            api_secret_key=env.api_secret_key,
            base_url=env.base_url,
            environment=env.environment,
        )

    @property
    def paper(self) -> bool:
        return self.environment == "paper" and "paper-api.alpaca.markets" in self.base_url

    def require_paper(self) -> None:
        if not self.paper:
            raise PaperTradingSafetyError(
                "v1 only supports Alpaca paper trading; use https://paper-api.alpaca.markets"
            )
        if not self.api_key_id or not self.api_secret_key:
            raise PaperTradingSafetyError("Alpaca paper API credentials are missing")


class AlpacaClientFactory:
    """Creates Alpaca SDK clients lazily so tests can run without alpaca-py."""

    def __init__(self, credentials: AlpacaCredentials | None = None):
        self.credentials = credentials or AlpacaCredentials.from_env()

    def trading_client(self) -> Any:
        self.credentials.require_paper()
        try:
            from alpaca.trading.client import TradingClient  # type: ignore
        except ModuleNotFoundError as exc:
            raise MissingDependencyError("Install alpaca-py to use Alpaca trading clients") from exc
        return TradingClient(
            self.credentials.api_key_id,
            self.credentials.api_secret_key,
            paper=True,
        )

    def stock_data_client(self) -> Any:
        self.credentials.require_paper()
        try:
            from alpaca.data.historical import StockHistoricalDataClient  # type: ignore
        except ModuleNotFoundError as exc:
            raise MissingDependencyError("Install alpaca-py to use Alpaca market data clients") from exc
        return StockHistoricalDataClient(
            self.credentials.api_key_id,
            self.credentials.api_secret_key,
        )
