"""Alpaca market data adapter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from ..errors import IroncladError, MissingDependencyError


@dataclass(frozen=True)
class Bar:
    symbol: str
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    timeframe: str


class MarketDataAdapter(Protocol):
    def get_stock_bars(
        self, symbols: list[str], timeframe: str, start: datetime, end: datetime
    ) -> list[Bar]: ...


class AlpacaMarketDataAdapter:
    def __init__(self, stock_data_client: Any, feed: str = "iex"):
        self.stock_data_client = stock_data_client
        self.feed = feed

    def get_stock_bars(
        self, symbols: list[str], timeframe: str, start: datetime, end: datetime
    ) -> list[Bar]:
        try:
            from alpaca.data.requests import StockBarsRequest  # type: ignore
            from alpaca.data.enums import DataFeed  # type: ignore
            from alpaca.data.timeframe import TimeFrame  # type: ignore
        except ModuleNotFoundError as exc:
            raise MissingDependencyError("Install alpaca-py to fetch Alpaca stock bars") from exc

        request = StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=_timeframe(timeframe, TimeFrame),
            start=start,
            end=end,
            feed=_feed(self.feed, DataFeed),
        )
        try:
            response = self.stock_data_client.get_stock_bars(request)
        except Exception as exc:
            raise _market_data_error(exc, self.feed)
        records: list[Bar] = []
        for symbol, bars in response.data.items():
            for bar in bars:
                records.append(
                    Bar(
                        symbol=symbol,
                        timestamp=str(bar.timestamp),
                        open=float(bar.open),
                        high=float(bar.high),
                        low=float(bar.low),
                        close=float(bar.close),
                        volume=float(bar.volume),
                        timeframe=timeframe,
                    )
                )
        return records


def _timeframe(value: str, timeframe_cls: Any) -> Any:
    normalized = value.lower()
    if normalized in {"1day", "day", "daily"}:
        return timeframe_cls.Day
    if normalized in {"1hour", "hour", "hourly"}:
        return timeframe_cls.Hour
    raise ValueError(f"Unsupported timeframe: {value}")


def _feed(value: str, data_feed_cls: Any) -> Any:
    normalized = value.lower()
    if normalized == "iex":
        return data_feed_cls.IEX
    if normalized == "sip":
        return data_feed_cls.SIP
    if normalized == "otc":
        return data_feed_cls.OTC
    raise ValueError(f"Unsupported Alpaca stock data feed: {value}")


def _market_data_error(exc: Exception, feed: str) -> IroncladError:
    message = str(exc)
    if "subscription does not permit querying recent SIP data" in message:
        return IroncladError(
            "Alpaca rejected recent SIP data. Set data.feed: iex for Basic market data, "
            "or upgrade your Alpaca data plan before using data.feed: sip."
        )
    return IroncladError(f"Alpaca market data request failed using feed '{feed}': {message}")
