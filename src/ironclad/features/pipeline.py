"""Feature generation from stored market data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import get_path
from ..data.parquet_store import ParquetStore
from ..errors import IroncladError
from .builder import build_hourly_feature_rows


def build_features_from_parquet(config: dict[str, Any]) -> dict[str, Any]:
    """Read stored daily/hourly bars, build features, and write feature Parquet."""

    store = ParquetStore(get_path(config, "data.parquet_root", "data/parquet"))
    daily_path = store.table_path("bars", "timeframe=1Day")
    hourly_path = store.table_path("bars", "timeframe=1Hour")
    if not _has_parquet(daily_path) or not _has_parquet(hourly_path):
        raise IroncladError(
            "bar Parquet data is missing; run `ironclad data fetch --profile <profile>` first"
        )

    daily_bars = store.read_records("bars", "timeframe=1Day")
    hourly_bars = store.read_records("bars", "timeframe=1Hour")
    rows = build_hourly_feature_rows(hourly_bars=hourly_bars, daily_bars=daily_bars)
    labeled_rows = [row for row in rows if row.get("label_next_close_return") is not None]
    if not labeled_rows:
        raise IroncladError("feature build produced no labeled rows; fetch a longer date range")

    output = store.write_records("features", labeled_rows)
    return {
        "status": "features_built",
        "daily_bars": len(daily_bars),
        "hourly_bars": len(hourly_bars),
        "feature_rows": len(labeled_rows),
        "feature_path": str(output),
    }


def feature_data_exists(config: dict[str, Any]) -> bool:
    root = Path(get_path(config, "data.parquet_root", "data/parquet"))
    return _has_parquet(root / "features")


def _has_parquet(path: Path) -> bool:
    return path.exists() and any(path.rglob("*.parquet"))
