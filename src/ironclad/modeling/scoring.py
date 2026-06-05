"""Saved-model scoring helpers."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from typing import Any

from ..errors import IroncladError, MissingDependencyError


def score_feature_rows(model_run: dict[str, Any], rows: list[dict[str, Any]]) -> list[float]:
    """Score feature dictionaries with a registered Keras model."""

    if not rows:
        return []
    artifact_path = Path(str(model_run["artifact_path"]))
    metadata = _load_metadata(artifact_path)
    feature_columns = metadata.get("feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise IroncladError(f"model metadata is missing feature_columns: {artifact_path}")

    try:
        import numpy as np  # type: ignore
    except ModuleNotFoundError as exc:
        raise MissingDependencyError("Install numpy to score models") from exc
    try:
        import tensorflow as tf  # type: ignore
    except ModuleNotFoundError as exc:
        raise MissingDependencyError("Install TensorFlow to score models") from exc

    matrix = np.array(
        [[_feature_value(row, str(column)) for column in feature_columns] for row in rows],
        dtype="float32",
    )
    model = tf.keras.models.load_model(artifact_path)
    predictions = model.predict(matrix, verbose=0)
    return [float(value) for value in np.asarray(predictions).reshape(-1)]


def _load_metadata(artifact_path: Path) -> dict[str, Any]:
    metadata_path = artifact_path.parent / "metadata.json"
    if not metadata_path.exists():
        raise IroncladError(f"model metadata not found: {metadata_path}")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _feature_value(row: dict[str, Any], column: str) -> float:
    value = row.get(column, 0.0)
    if value is None:
        return 0.0
    numeric = float(value)
    if not isfinite(numeric):
        return 0.0
    return numeric
