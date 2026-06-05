"""Feature generation from stored market data."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..config import get_path
from ..data.parquet_store import ParquetStore
from ..errors import IroncladError
from .builder import build_hourly_feature_rows


def build_features_from_parquet(
    config: dict[str, Any],
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Read stored daily/hourly bars, build features, and write feature Parquet."""

    store = ParquetStore(get_path(config, "data.parquet_root", "data/parquet"))
    daily_path = store.table_path("bars", "timeframe=1Day")
    hourly_path = store.table_path("bars", "timeframe=1Hour")
    _emit_progress(
        progress_callback,
        "input_checked",
        {"daily_path": str(daily_path), "hourly_path": str(hourly_path)},
    )
    if not _has_parquet(daily_path) or not _has_parquet(hourly_path):
        raise IroncladError(
            "bar Parquet data is missing; run `ironclad data fetch --profile <profile>` first"
        )

    _emit_progress(progress_callback, "read_daily_started", {"path": str(daily_path)})
    daily_bars = store.read_records("bars", "timeframe=1Day")
    _emit_progress(progress_callback, "read_daily_finished", {"daily_bars": len(daily_bars)})
    _emit_progress(progress_callback, "read_hourly_started", {"path": str(hourly_path)})
    hourly_bars = store.read_records("bars", "timeframe=1Hour")
    _emit_progress(progress_callback, "read_hourly_finished", {"hourly_bars": len(hourly_bars)})
    _emit_progress(progress_callback, "build_rows_started", {"hourly_bars": len(hourly_bars)})
    rows = build_hourly_feature_rows(
        hourly_bars=hourly_bars,
        daily_bars=daily_bars,
        progress_callback=progress_callback,
    )
    _emit_progress(progress_callback, "build_rows_finished", {"feature_rows": len(rows)})
    labeled_rows = [row for row in rows if row.get("label_next_close_return") is not None]
    _emit_progress(progress_callback, "labels_filtered", {"labeled_rows": len(labeled_rows)})
    if not labeled_rows:
        raise IroncladError("feature build produced no labeled rows; fetch a longer date range")
    max_abs_label_return = float(get_path(config, "features.max_abs_label_return", 0.5))
    label_outliers = _winsorize_label_outliers(labeled_rows, max_abs_label_return)
    _emit_progress(
        progress_callback,
        "label_outliers_checked",
        {"label_outliers": label_outliers, "max_abs_label_return": max_abs_label_return},
    )

    _emit_progress(progress_callback, "write_features_started", {"records": len(labeled_rows)})
    output = store.write_records("features", labeled_rows)
    _emit_progress(progress_callback, "write_features_finished", {"path": str(output)})
    return {
        "status": "features_built",
        "daily_bars": len(daily_bars),
        "hourly_bars": len(hourly_bars),
        "feature_rows": len(labeled_rows),
        "label_outliers": label_outliers,
        "max_abs_label_return": max_abs_label_return,
        "feature_path": str(output),
    }


def feature_data_exists(config: dict[str, Any]) -> bool:
    root = Path(get_path(config, "data.parquet_root", "data/parquet"))
    return _has_parquet(root / "features")


def _emit_progress(
    progress_callback: Callable[[str, dict[str, Any]], None] | None,
    step: str,
    details: dict[str, Any],
) -> None:
    if progress_callback is not None:
        progress_callback(step, details)


def _has_parquet(path: Path) -> bool:
    return path.exists() and any(path.rglob("*.parquet"))


def _winsorize_label_outliers(rows: list[dict[str, Any]], max_abs_return: float) -> int:
    if max_abs_return <= 0:
        return 0
    count = 0
    for row in rows:
        label = float(row["label_next_close_return"])
        clipped = max(-max_abs_return, min(max_abs_return, label))
        if clipped != label:
            row["label_next_close_return"] = clipped
            count += 1
    return count
