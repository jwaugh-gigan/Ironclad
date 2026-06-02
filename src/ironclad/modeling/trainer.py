"""Training entrypoints."""

from __future__ import annotations

import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import get_path, load_training_profiles
from ..errors import IroncladError, MissingDependencyError
from ..features import feature_data_exists
from ..state import StateStore


def train_model(config: dict[str, Any], profile_name: str) -> dict[str, Any]:
    profiles = load_training_profiles()
    profile = profiles[profile_name]
    parquet_root = Path(get_path(config, "data.parquet_root", "data/parquet"))
    feature_path = parquet_root / "features"
    if not feature_data_exists(config):
        return {
            "status": "no_feature_data",
            "message": "run `ironclad features build --profile "
            f"{profile_name}` after fetching bars, then rerun training",
            "profile": profile_name,
            "settings": profile,
        }

    try:
        import pandas as pd  # type: ignore
    except ModuleNotFoundError as exc:
        raise MissingDependencyError("Install pandas and pyarrow to load feature data") from exc

    try:
        import tensorflow as tf  # type: ignore
    except ModuleNotFoundError as exc:
        raise MissingDependencyError("Install TensorFlow to train models") from exc
    gpu_devices = tf.config.list_physical_devices("GPU")
    for gpu in gpu_devices:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    if profile.get("require_gpu") and not gpu_devices:
        raise IroncladError(
            f"profile '{profile_name}' requires a visible TensorFlow GPU; "
            "set the CUDA library path or use --profile macbook for CPU training"
        )

    dataframe = pd.read_parquet(feature_path)
    target = "label_next_close_return"
    if target not in dataframe.columns:
        raise ValueError(f"feature data must include {target}")
    dataframe = dataframe.dropna(subset=[target])
    if "timestamp" in dataframe.columns:
        dataframe = dataframe.sort_values(["timestamp", "symbol"] if "symbol" in dataframe.columns else ["timestamp"])
    feature_columns = [
        column
        for column in dataframe.columns
        if column not in {"symbol", "timestamp", target} and dataframe[column].dtype.kind in {"i", "u", "f", "b"}
    ]
    if not feature_columns:
        raise ValueError("feature data has no numeric feature columns")

    split_index = max(1, int(len(dataframe) * 0.8))
    train_df = dataframe.iloc[:split_index]
    test_df = dataframe.iloc[split_index:] if split_index < len(dataframe) else dataframe.iloc[:0]
    train_x = train_df[feature_columns].to_numpy(dtype="float32")
    train_y = train_df[target].to_numpy(dtype="float32")
    test_x = test_df[feature_columns].to_numpy(dtype="float32")
    test_y = test_df[target].to_numpy(dtype="float32")
    module = _import_model_module(config.get("model", {}).get("module", "models.default_ranker"))
    model = module.build_model((len(feature_columns),), config.get("model", {}))
    normalization_adapted = _adapt_normalization(model, train_x)
    validation_split = float(profile.get("validation_split", 0.0))
    callbacks = _training_callbacks(tf, profile, bool(validation_split))
    history = model.fit(
        train_x,
        train_y,
        batch_size=int(profile.get("batch_size", 64)),
        epochs=int(profile.get("epochs", 5)),
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=0,
    )
    metrics: dict[str, Any] = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "epochs_ran": int(len(history.epoch)),
    }
    metrics.update(_best_history_metrics(history.history))
    if len(test_df):
        evaluation = model.evaluate(test_x, test_y, verbose=0, return_dict=True)
        metrics.update({name: float(value) for name, value in evaluation.items()})

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    registry = Path(get_path(config, "model.registry_path", "models/registry"))
    artifact_dir = registry / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / "model.keras"
    model.save(artifact_path)
    metadata_path = artifact_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "feature_columns": feature_columns,
                "profile": profile_name,
                "profile_settings": profile,
                "metrics": metrics,
                "normalization_adapted": normalization_adapted,
                "tensorflow_version": tf.__version__,
                "gpu_devices": [device.name for device in gpu_devices],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    store = StateStore(get_path(config, "state.database_path"))
    try:
        store.register_model(run_id, str(artifact_path), config, metrics, passed_gate=False)
    finally:
        store.close()
    return {
        "status": "trained",
        "run_id": run_id,
        "artifact_path": str(artifact_path),
        "metadata_path": str(metadata_path),
        "profile": profile_name,
        "metrics": metrics,
    }


def _adapt_normalization(model: Any, train_x: Any) -> bool:
    try:
        layer = model.get_layer("feature_normalization")
    except ValueError:
        return False
    adapt = getattr(layer, "adapt", None)
    if adapt is None:
        return False
    adapt(train_x)
    return True


def _training_callbacks(tf: Any, profile: dict[str, Any], use_validation: bool) -> list[Any]:
    monitor = "val_loss" if use_validation else "loss"
    callbacks: list[Any] = []
    patience = int(profile.get("early_stopping_patience", 0))
    if patience > 0:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor,
                patience=patience,
                restore_best_weights=True,
            )
        )
    reduce_lr_patience = int(profile.get("reduce_lr_patience", 0))
    if reduce_lr_patience > 0:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor,
                patience=reduce_lr_patience,
                factor=0.5,
                min_lr=float(profile.get("min_learning_rate", 0.00001)),
            )
        )
    return callbacks


def _best_history_metrics(history: dict[str, list[float]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for name, values in history.items():
        if not values:
            continue
        metrics[f"final_{name}"] = float(values[-1])
        if name.endswith("loss"):
            metrics[f"best_{name}"] = float(min(values))
    return metrics


def _import_model_module(module_name: str):
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError:
        project_root = Path.cwd()
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        return importlib.import_module(module_name)
