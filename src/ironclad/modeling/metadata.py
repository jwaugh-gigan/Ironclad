"""Model approval and feature-data metadata helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..config import get_path
from ..errors import IroncladError, MissingDependencyError
from ..universe import UniverseService

TARGET_COLUMN = "label_next_close_return"


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def infer_feature_columns(dataframe: Any, target: str = TARGET_COLUMN) -> list[str]:
    return [
        column
        for column in dataframe.columns
        if column not in {"symbol", "timestamp", target}
        and dataframe[column].dtype.kind in {"i", "u", "f", "b"}
    ]


def sorted_labeled_feature_dataframe(dataframe: Any, target: str = TARGET_COLUMN) -> Any:
    if target not in dataframe.columns:
        raise ValueError(f"feature data must include {target}")
    dataframe = dataframe.dropna(subset=[target])
    if "timestamp" in dataframe.columns:
        dataframe = dataframe.sort_values(
            ["timestamp", "symbol"] if "symbol" in dataframe.columns else ["timestamp"]
        )
    return dataframe.reset_index(drop=True)


def feature_dataframe_metadata(
    dataframe: Any,
    feature_columns: list[str],
    target: str = TARGET_COLUMN,
) -> dict[str, Any]:
    hash_columns = [column for column in ["symbol", "timestamp", target, *feature_columns] if column in dataframe.columns]
    missing_features = [column for column in feature_columns if column not in dataframe.columns]
    if missing_features:
        raise IroncladError(f"feature data is missing model feature columns: {missing_features}")

    digest = hashlib.sha256()
    digest.update(json.dumps(hash_columns, sort_keys=True).encode("utf-8"))
    if hash_columns:
        try:
            import pandas as pd  # type: ignore
        except ModuleNotFoundError as exc:
            raise MissingDependencyError("Install pandas to fingerprint feature data") from exc

        hashed = pd.util.hash_pandas_object(
            dataframe[hash_columns].reset_index(drop=True),
            index=True,
        ).to_numpy(dtype="uint64")
        digest.update(hashed.tobytes())

    timestamps = dataframe["timestamp"] if "timestamp" in dataframe.columns else []
    symbols = dataframe["symbol"] if "symbol" in dataframe.columns else []
    unique_symbols = sorted({str(symbol).upper() for symbol in symbols})
    return {
        "hash": digest.hexdigest(),
        "target": target,
        "feature_columns": list(feature_columns),
        "hash_columns": hash_columns,
        "rows": int(len(dataframe)),
        "symbols": len(unique_symbols),
        "symbols_hash": stable_hash(unique_symbols),
        "start_timestamp": str(timestamps.iloc[0]) if len(timestamps) else None,
        "end_timestamp": str(timestamps.iloc[-1]) if len(timestamps) else None,
    }


def current_feature_metadata_from_config(
    config: dict[str, Any],
    feature_columns: list[str] | None = None,
    target: str = TARGET_COLUMN,
) -> dict[str, Any]:
    feature_path = Path(get_path(config, "data.parquet_root", "data/parquet")) / "features"
    if not feature_path.exists() or not any(feature_path.rglob("*.parquet")):
        raise IroncladError("feature Parquet data is missing; run `ironclad features build` first")
    try:
        import pandas as pd  # type: ignore
    except ModuleNotFoundError as exc:
        raise MissingDependencyError("Install pandas and pyarrow to load feature data") from exc

    dataframe = sorted_labeled_feature_dataframe(pd.read_parquet(feature_path), target=target)
    columns = feature_columns or infer_feature_columns(dataframe, target=target)
    return feature_dataframe_metadata(dataframe, columns, target=target)


def build_approval_metadata(
    config: dict[str, Any],
    feature_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config_snapshot = approval_config_snapshot(config)
    universe_snapshot = approval_universe_snapshot(config)
    features = feature_metadata or {}
    return {
        "config": {
            "hash": stable_hash(config_snapshot),
            "snapshot": config_snapshot,
        },
        "universe": {
            "hash": stable_hash(universe_snapshot),
            **universe_snapshot,
        },
        "features": {
            "hash": stable_hash(features) if features else None,
            "metadata": features,
        },
    }


def build_model_approval_metadata(config: dict[str, Any], artifact_path: str | Path) -> dict[str, Any]:
    artifact_metadata = load_artifact_metadata(Path(artifact_path))
    feature_metadata = artifact_metadata.get("feature_metadata")
    return build_approval_metadata(config, feature_metadata if isinstance(feature_metadata, dict) else None)


def build_current_approval_metadata(
    config: dict[str, Any],
    stored_approval_metadata: dict[str, Any] | None = None,
    current_feature_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    stored_features = ((stored_approval_metadata or {}).get("features") or {}).get("metadata") or {}
    feature_metadata = current_feature_metadata
    if feature_metadata is None and stored_features:
        feature_columns = stored_features.get("feature_columns")
        target = str(stored_features.get("target") or TARGET_COLUMN)
        feature_metadata = current_feature_metadata_from_config(
            config,
            feature_columns=list(feature_columns) if isinstance(feature_columns, list) else None,
            target=target,
        )
    return build_approval_metadata(config, feature_metadata)


def approval_metadata_blockers(stored: dict[str, Any], current: dict[str, Any]) -> list[str]:
    blockers: list[str] = []
    for section in ("config", "universe", "features"):
        stored_hash = ((stored or {}).get(section) or {}).get("hash")
        current_hash = ((current or {}).get(section) or {}).get("hash")
        if stored_hash != current_hash:
            blockers.append(f"stale_{section}_metadata")
    return blockers


def load_artifact_metadata(artifact_path: Path) -> dict[str, Any]:
    metadata_path = artifact_path.parent / "metadata.json"
    if not metadata_path.exists():
        return {}
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def approval_config_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    data = dict(config.get("data", {}))
    data.pop("root", None)
    data.pop("parquet_root", None)
    model = dict(config.get("model", {}))
    model.pop("approved_run_id", None)
    model.pop("registry_path", None)
    return {
        "environment": config.get("environment"),
        "data": data,
        "trading": config.get("trading", {}),
        "position_sizing": config.get("position_sizing", {}),
        "risk": config.get("risk", {}),
        "model": model,
        "backtest": config.get("backtest", {}),
    }


def approval_universe_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    universe_config = config.get("universe", {})
    try:
        symbols = UniverseService(config).resolve_without_remote()
        max_symbols = universe_config.get("max_symbols")
        if max_symbols:
            symbols = symbols[: int(max_symbols)]
        normalized_symbols = [str(symbol).upper() for symbol in symbols]
        return {
            "mode": universe_config.get("mode"),
            "max_symbols": universe_config.get("max_symbols"),
            "filters": universe_config.get("filters", {}),
            "symbol_count": len(normalized_symbols),
            "symbols_hash": stable_hash(normalized_symbols),
        }
    except Exception as exc:
        return {
            "mode": universe_config.get("mode"),
            "max_symbols": universe_config.get("max_symbols"),
            "filters": universe_config.get("filters", {}),
            "symbol_count": None,
            "symbols_hash": None,
            "resolution_error": str(exc),
        }
