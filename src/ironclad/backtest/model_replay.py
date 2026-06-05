"""Run historical model replay from stored feature data."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

from ..config import get_path
from ..errors import IroncladError, MissingDependencyError
from ..modeling.metadata import (
    TARGET_COLUMN,
    feature_dataframe_metadata,
    load_artifact_metadata,
    sorted_labeled_feature_dataframe,
)
from ..modeling.scoring import score_feature_rows
from ..trading import Prediction
from .replay import HourlyReplayBacktester, ReplayEvent


def run_model_replay(config: dict[str, Any], model_run: dict[str, Any]) -> dict[str, Any]:
    rows = _load_holdout_feature_rows(config, model_run)
    scores = score_feature_rows(model_run, rows)
    events_by_timestamp: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for row, score in zip(rows, scores, strict=True):
        timestamp = str(row["timestamp"])
        symbol = str(row["symbol"])
        price = float(row["close"])
        event = events_by_timestamp.setdefault(timestamp, {"predictions": [], "prices": {}, "market_stats": {}})
        event["predictions"].append(Prediction(symbol=symbol, score=float(score), price=price))
        event["prices"][symbol] = price
        event["market_stats"][symbol] = {
            "price": price,
            "avg_dollar_volume": float(row.get("daily_close", price)) * float(row.get("daily_volume", 0)),
        }
    events = [
        ReplayEvent(
            timestamp=timestamp,
            predictions=payload["predictions"],
            prices=payload["prices"],
            market_stats=payload["market_stats"],
        )
        for timestamp, payload in events_by_timestamp.items()
    ]
    if not events:
        raise IroncladError("backtest replay produced no events")
    metrics = HourlyReplayBacktester(config).run(events)
    metrics["holdout_replay"] = 1
    metrics["holdout_rows"] = len(rows)
    metrics["holdout_events"] = len(events)
    return metrics


def _load_holdout_feature_rows(config: dict[str, Any], model_run: dict[str, Any]) -> list[dict[str, Any]]:
    dataframe = _load_feature_dataframe(config)
    artifact_metadata = load_artifact_metadata(Path(str(model_run["artifact_path"])))
    data_split = artifact_metadata.get("data_split")
    feature_metadata = artifact_metadata.get("feature_metadata")
    feature_columns = artifact_metadata.get("feature_columns")
    if not isinstance(data_split, dict) or "split_index" not in data_split:
        raise IroncladError("model metadata is missing chronological holdout split information")
    if not isinstance(feature_metadata, dict) or not isinstance(feature_columns, list):
        raise IroncladError("model metadata is missing feature fingerprint information")

    current_metadata = feature_dataframe_metadata(
        dataframe,
        [str(column) for column in feature_columns],
        target=str(feature_metadata.get("target") or TARGET_COLUMN),
    )
    if current_metadata.get("hash") != feature_metadata.get("hash"):
        raise IroncladError("current feature data does not match the model training feature metadata")

    split_index = int(data_split["split_index"])
    holdout = dataframe.iloc[split_index:] if split_index < len(dataframe) else dataframe.iloc[:0]
    if holdout.empty:
        raise IroncladError("model metadata holdout split produced no replay rows")
    return list(holdout.to_dict(orient="records"))


def _load_feature_dataframe(config: dict[str, Any]) -> Any:
    feature_path = Path(get_path(config, "data.parquet_root", "data/parquet")) / "features"
    if not feature_path.exists() or not any(feature_path.rglob("*.parquet")):
        raise IroncladError("feature Parquet data is missing; run `ironclad features build` first")
    try:
        import pandas as pd  # type: ignore
    except ModuleNotFoundError as exc:
        raise MissingDependencyError("Install pandas and pyarrow to load feature data") from exc
    dataframe = pd.read_parquet(feature_path)
    if dataframe.empty:
        raise IroncladError("feature Parquet data is empty")
    required = {"symbol", "timestamp", "close"}
    missing = sorted(required - set(dataframe.columns))
    if missing:
        raise IroncladError(f"feature data is missing required columns: {missing}")
    return sorted_labeled_feature_dataframe(dataframe, target=TARGET_COLUMN)
