"""Training entrypoints."""

from __future__ import annotations

import importlib
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..config import get_path, load_training_profiles
from ..errors import IroncladError, MissingDependencyError
from ..features import feature_data_exists
from ..state import StateStore
from .metadata import (
    TARGET_COLUMN,
    build_approval_metadata,
    feature_dataframe_metadata,
    infer_feature_columns,
    sorted_labeled_feature_dataframe,
)


def train_model(
    config: dict[str, Any],
    profile_name: str,
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    profiles = load_training_profiles()
    profile = profiles[profile_name]
    _emit_progress(progress_callback, "profile_loaded", {"profile": profile_name, "settings": profile})
    parquet_root = Path(get_path(config, "data.parquet_root", "data/parquet"))
    feature_path = parquet_root / "features"
    if not feature_data_exists(config):
        _emit_progress(progress_callback, "no_feature_data", {"feature_path": str(feature_path)})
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
    _emit_progress(progress_callback, "pandas_loaded", {})

    try:
        import tensorflow as tf  # type: ignore
    except ModuleNotFoundError as exc:
        raise MissingDependencyError("Install TensorFlow to train models") from exc
    _emit_progress(progress_callback, "tensorflow_loaded", {"tensorflow_version": tf.__version__})
    gpu_devices = tf.config.list_physical_devices("GPU")
    for gpu in gpu_devices:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    _emit_progress(
        progress_callback,
        "gpu_check",
        {"gpu_count": len(gpu_devices), "gpu_devices": [device.name for device in gpu_devices]},
    )
    if profile.get("require_gpu") and not gpu_devices:
        raise IroncladError(
            f"profile '{profile_name}' requires a visible TensorFlow GPU; "
            "set the CUDA library path or use --profile macbook for CPU training"
        )

    _emit_progress(progress_callback, "features_load_started", {"path": str(feature_path)})
    dataframe = pd.read_parquet(feature_path)
    _emit_progress(progress_callback, "features_load_finished", {"rows": int(len(dataframe))})
    target = TARGET_COLUMN
    dataframe = sorted_labeled_feature_dataframe(dataframe, target=target)
    feature_columns = infer_feature_columns(dataframe, target=target)
    if not feature_columns:
        raise ValueError("feature data has no numeric feature columns")
    feature_metadata = feature_dataframe_metadata(dataframe, feature_columns, target=target)
    _emit_progress(
        progress_callback,
        "feature_schema_inferred",
        {"feature_columns": len(feature_columns), "rows": int(len(dataframe))},
    )

    split_index = max(1, int(len(dataframe) * 0.8))
    train_df = dataframe.iloc[:split_index]
    test_df = dataframe.iloc[split_index:] if split_index < len(dataframe) else dataframe.iloc[:0]
    data_split = _data_split_metadata(dataframe, split_index)
    train_df, test_df, label_outlier_metadata = _winsorize_label_outliers(
        train_df,
        test_df,
        target,
        _label_outlier_settings(config, profile),
    )
    _emit_progress(
        progress_callback,
        "data_split_ready",
        {
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "label_outlier_rows": int(label_outlier_metadata.get("clipped_rows", 0)),
        },
    )
    train_x = train_df[feature_columns].to_numpy(dtype="float32")
    train_y = train_df[target].to_numpy(dtype="float32")
    test_x = test_df[feature_columns].to_numpy(dtype="float32")
    test_y = test_df[target].to_numpy(dtype="float32")
    module = _import_model_module(config.get("model", {}).get("module", "models.default_ranker"))
    _emit_progress(progress_callback, "model_module_loaded", {"module": module.__name__})
    model = module.build_model((len(feature_columns),), config.get("model", {}))
    _emit_progress(progress_callback, "model_built", {"input_features": len(feature_columns)})
    normalization_adapted = _adapt_normalization(model, train_x)
    _emit_progress(progress_callback, "normalization_adapted", {"adapted": normalization_adapted})
    validation_split = float(profile.get("validation_split", 0.0))
    epochs = int(profile.get("epochs", 5))
    callbacks = _training_callbacks(tf, profile, bool(validation_split), progress_callback, epochs)
    _emit_progress(
        progress_callback,
        "training_started",
        {"epochs": epochs, "batch_size": int(profile.get("batch_size", 64)), "validation_split": validation_split},
    )
    history = model.fit(
        train_x,
        train_y,
        batch_size=int(profile.get("batch_size", 64)),
        epochs=epochs,
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=0,
    )
    _emit_progress(progress_callback, "training_finished", {"epochs_ran": int(len(history.epoch))})
    metrics: dict[str, Any] = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "epochs_ran": int(len(history.epoch)),
        "label_outlier_rows": int(label_outlier_metadata.get("clipped_rows", 0)),
    }
    metrics.update(_best_history_metrics(history.history))
    if len(test_df):
        _emit_progress(progress_callback, "evaluation_started", {"test_rows": int(len(test_df))})
        evaluation = model.evaluate(test_x, test_y, verbose=0, return_dict=True)
        metrics.update({name: float(value) for name, value in evaluation.items()})
        _emit_progress(progress_callback, "evaluation_finished", {name: float(value) for name, value in evaluation.items()})
    metrics.update(
        {
            "feature_schema_version": str(get_path(config, "features.schema_version", "v1")),
            "label_version": str(get_path(config, "features.label_version", "next_close_return_v1")),
            "data_hash": _data_hash(dataframe),
            "train_start": _timestamp_bound(train_df, first=True),
            "train_end": _timestamp_bound(train_df, first=False),
            "test_start": _timestamp_bound(test_df, first=True),
            "test_end": _timestamp_bound(test_df, first=False),
        }
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    registry = Path(get_path(config, "model.registry_path", "models/registry"))
    artifact_dir = registry / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / "model.keras"
    _emit_progress(progress_callback, "artifact_save_started", {"artifact_path": str(artifact_path)})
    model.save(artifact_path)
    metadata_path = artifact_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "feature_columns": feature_columns,
                "feature_schema_version": metrics["feature_schema_version"],
                "label_version": metrics["label_version"],
                "data_hash": metrics["data_hash"],
                "universe": config.get("universe", {}),
                "profile": profile_name,
                "profile_settings": profile,
                "metrics": metrics,
                "feature_metadata": feature_metadata,
                "data_split": data_split,
                "label_outliers": label_outlier_metadata,
                "approval_metadata": build_approval_metadata(config, feature_metadata),
                "normalization_adapted": normalization_adapted,
                "tensorflow_version": tf.__version__,
                "gpu_devices": [device.name for device in gpu_devices],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _emit_progress(
        progress_callback,
        "artifact_save_finished",
        {"artifact_path": str(artifact_path), "metadata_path": str(metadata_path)},
    )

    store = StateStore(get_path(config, "state.database_path"))
    try:
        store.register_model(
            run_id,
            str(artifact_path),
            config,
            metrics,
            passed_gate=False,
            approval_metadata=build_approval_metadata(config, feature_metadata),
        )
        _emit_progress(progress_callback, "state_registered", {"run_id": run_id})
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


def _data_split_metadata(dataframe: Any, split_index: int) -> dict[str, Any]:
    holdout_df = dataframe.iloc[split_index:] if split_index < len(dataframe) else dataframe.iloc[:0]
    train_df = dataframe.iloc[:split_index]
    return {
        "method": "chronological_80_20",
        "split_index": int(split_index),
        "train_rows": int(len(train_df)),
        "holdout_rows": int(len(holdout_df)),
        "holdout_start_timestamp": _timestamp_at(holdout_df, 0),
        "holdout_end_timestamp": _timestamp_at(holdout_df, -1),
    }


def _timestamp_at(dataframe: Any, index: int) -> str | None:
    if dataframe.empty or "timestamp" not in dataframe.columns:
        return None
    return str(dataframe.iloc[index]["timestamp"])


def _label_outlier_settings(config: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "enabled": True,
        "lower_quantile": 0.01,
        "upper_quantile": 0.99,
        "min_rows": 20,
    }
    model_settings = config.get("model", {}).get("label_outliers")
    if isinstance(model_settings, dict):
        settings.update(model_settings)
    elif model_settings is False:
        settings["enabled"] = False
    profile_settings = profile.get("label_outliers")
    if isinstance(profile_settings, dict):
        settings.update(profile_settings)
    elif profile_settings is False:
        settings["enabled"] = False
    return settings


def _winsorize_label_outliers(
    train_df: Any,
    test_df: Any,
    target: str,
    settings: dict[str, Any],
) -> tuple[Any, Any, dict[str, Any]]:
    metadata: dict[str, Any] = {
        "enabled": bool(settings.get("enabled", True)),
        "method": "train_quantile_winsorization",
        "target": target,
        "lower_quantile": float(settings.get("lower_quantile", 0.01)),
        "upper_quantile": float(settings.get("upper_quantile", 0.99)),
        "min_rows": int(settings.get("min_rows", 20)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_clipped_rows": 0,
        "test_clipped_rows": 0,
        "clipped_rows": 0,
    }
    if not metadata["enabled"] or len(train_df) < metadata["min_rows"] or train_df.empty:
        return train_df, test_df, metadata

    lower_quantile = metadata["lower_quantile"]
    upper_quantile = metadata["upper_quantile"]
    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("label outlier quantiles must satisfy 0 <= lower < upper <= 1")

    labels = train_df[target].astype("float64")
    lower_bound = float(labels.quantile(lower_quantile))
    upper_bound = float(labels.quantile(upper_quantile))
    if lower_bound > upper_bound:
        return train_df, test_df, metadata

    metadata["lower_bound"] = lower_bound
    metadata["upper_bound"] = upper_bound
    train_df, train_clipped = _clip_label_frame(train_df, target, lower_bound, upper_bound)
    test_df, test_clipped = _clip_label_frame(test_df, target, lower_bound, upper_bound)
    metadata["train_clipped_rows"] = train_clipped
    metadata["test_clipped_rows"] = test_clipped
    metadata["clipped_rows"] = train_clipped + test_clipped
    return train_df, test_df, metadata


def _clip_label_frame(dataframe: Any, target: str, lower_bound: float, upper_bound: float) -> tuple[Any, int]:
    if dataframe.empty:
        return dataframe, 0
    clipped = dataframe.copy()
    outside = (clipped[target] < lower_bound) | (clipped[target] > upper_bound)
    clipped[target] = clipped[target].clip(lower=lower_bound, upper=upper_bound)
    return clipped, int(outside.sum())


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


def _training_callbacks(
    tf: Any,
    profile: dict[str, Any],
    use_validation: bool,
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
    epochs: int = 0,
) -> list[Any]:
    monitor = "val_loss" if use_validation else "loss"
    callbacks: list[Any] = []
    if progress_callback is not None:
        callbacks.append(_epoch_progress_callback(tf, progress_callback, epochs))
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


def _epoch_progress_callback(
    tf: Any,
    progress_callback: Callable[[str, dict[str, Any]], None],
    epochs: int,
) -> Any:
    class EpochProgress(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
            progress_callback(
                "epoch_finished",
                {
                    "epoch": int(epoch) + 1,
                    "epochs": int(epochs),
                    "metrics": _float_metrics(logs or {}),
                },
            )

    return EpochProgress()


def _float_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    converted: dict[str, Any] = {}
    for name, value in metrics.items():
        try:
            converted[name] = float(value)
        except (TypeError, ValueError):
            converted[name] = str(value)
    return converted


def _emit_progress(
    progress_callback: Callable[[str, dict[str, Any]], None] | None,
    step: str,
    details: dict[str, Any],
) -> None:
    if progress_callback is not None:
        progress_callback(step, details)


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


def _data_hash(dataframe: Any) -> str:
    columns = [column for column in ("symbol", "timestamp", "label_next_close_return") if column in dataframe.columns]
    payload = dataframe[columns].to_json(orient="records", date_format="iso") if columns else dataframe.to_json()
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _timestamp_bound(dataframe: Any, first: bool) -> str | None:
    if dataframe.empty or "timestamp" not in dataframe.columns:
        return None
    value = dataframe["timestamp"].iloc[0 if first else -1]
    return str(value)
