"""Universe resolution and filtering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import get_path
from ..errors import ConfigError, IroncladError
from ..simple_yaml import load_yaml


@dataclass(frozen=True)
class Asset:
    symbol: str
    name: str = ""
    status: str = "active"
    tradable: bool = True
    asset_class: str = "us_equity"
    exchange: str = ""
    fractionable: bool = True
    attributes: tuple[str, ...] = ()

    @classmethod
    def from_alpaca(cls, value: Any) -> "Asset":
        attributes = getattr(value, "attributes", ()) or ()
        return cls(
            symbol=str(getattr(value, "symbol", "")),
            name=str(getattr(value, "name", "")),
            status=str(getattr(value, "status", "")),
            tradable=bool(getattr(value, "tradable", False)),
            asset_class=str(getattr(value, "asset_class", "us_equity")).lower(),
            exchange=str(getattr(value, "exchange", "")),
            fractionable=bool(getattr(value, "fractionable", True)),
            attributes=tuple(str(item).lower() for item in attributes),
        )


class UniverseService:
    def __init__(self, config: dict[str, Any], trading_adapter: Any | None = None):
        self.config = config
        self.trading_adapter = trading_adapter

    def resolve_without_remote(self) -> list[str]:
        mode = get_path(self.config, "universe.mode")
        if mode == "watchlist":
            return normalize_symbols(get_path(self.config, "universe.watchlist", []))
        if mode == "sp500":
            return self._load_sp500()
        if mode == "full_market":
            raise IroncladError("full_market universe requires an Alpaca trading adapter")
        raise ConfigError(f"Unsupported universe mode: {mode}")

    def resolve(self, market_stats: dict[str, dict[str, float]] | None = None) -> list[str]:
        mode = get_path(self.config, "universe.mode")
        if mode in {"watchlist", "sp500"}:
            symbols = self.resolve_without_remote()
            return self._apply_max_symbols(symbols)
        if mode == "full_market":
            if self.trading_adapter is None:
                raise IroncladError("full_market universe requires an Alpaca trading adapter")
            assets = [Asset.from_alpaca(asset) for asset in self.trading_adapter.list_assets()]
            filters = get_path(self.config, "universe.filters", {})
            filtered = filter_assets(
                assets,
                include_etfs=bool(filters.get("include_etfs", False)),
                include_otc=bool(filters.get("include_otc", False)),
                min_price=filters.get("min_price"),
                min_avg_dollar_volume=filters.get("min_avg_dollar_volume"),
                market_stats=market_stats or {},
            )
            return self._apply_max_symbols([asset.symbol for asset in filtered])
        raise ConfigError(f"Unsupported universe mode: {mode}")

    def _load_sp500(self) -> list[str]:
        path = Path(get_path(self.config, "universe.sp500_file", "configs/universes/sp500.yaml"))
        data = load_yaml(path)
        if not isinstance(data, dict) or not isinstance(data.get("symbols"), list):
            raise ConfigError(f"{path} must contain a symbols list")
        return normalize_symbols(data["symbols"])

    def _apply_max_symbols(self, symbols: list[str]) -> list[str]:
        max_symbols = get_path(self.config, "universe.max_symbols")
        if max_symbols:
            return symbols[: int(max_symbols)]
        return symbols


def normalize_symbols(symbols: list[Any]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for symbol in symbols:
        text = str(symbol).strip().upper()
        if text and text not in seen:
            normalized.append(text)
            seen.add(text)
    return normalized


def filter_assets(
    assets: list[Asset],
    include_etfs: bool = False,
    include_otc: bool = False,
    min_price: float | None = None,
    min_avg_dollar_volume: float | None = None,
    market_stats: dict[str, dict[str, float]] | None = None,
) -> list[Asset]:
    market_stats = market_stats or {}
    filtered: list[Asset] = []
    for asset in assets:
        if not asset.symbol or asset.status.lower() != "active" or not asset.tradable:
            continue
        if asset.asset_class not in {"us_equity", "assetclass.us_equity"}:
            continue
        if not include_otc and asset.exchange.upper() == "OTC":
            continue
        if not include_etfs and "etf" in asset.attributes:
            continue
        stats = market_stats.get(asset.symbol, {})
        if min_price is not None and stats.get("price", min_price) < min_price:
            continue
        if (
            min_avg_dollar_volume is not None
            and stats.get("avg_dollar_volume", min_avg_dollar_volume) < min_avg_dollar_volume
        ):
            continue
        filtered.append(asset)
    return sorted(filtered, key=lambda item: item.symbol)
