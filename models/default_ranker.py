"""Default TensorFlow tabular ranker.

This module is intentionally small and easy to replace. Custom models should
keep the same `build_model(input_shape, config)` entrypoint.
"""

from __future__ import annotations

from typing import Any


def build_model(input_shape: tuple[int, ...], config: dict[str, Any] | None = None):
    config = config or {}
    try:
        import tensorflow as tf  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install TensorFlow to build the default ranker") from exc

    hidden_units = config.get("hidden_units", [256, 128, 64, 32])
    dropout = float(config.get("dropout", 0.20))
    learning_rate = float(config.get("learning_rate", 0.0005))
    weight_decay = float(config.get("weight_decay", 0.00001))
    l2 = float(config.get("l2", 0.00001))

    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Normalization(name="feature_normalization")(inputs)
    for units in hidden_units:
        x = tf.keras.layers.Dense(
            int(units),
            activation="relu",
            kernel_initializer="he_normal",
            kernel_regularizer=tf.keras.regularizers.L2(l2),
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(1, activation="linear", name="next_close_return")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay),
        loss=tf.keras.losses.Huber(delta=float(config.get("huber_delta", 0.02))),
        metrics=[
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
            tf.keras.metrics.MeanSquaredError(name="mse"),
        ],
    )
    return model


def model_spec() -> dict[str, Any]:
    return {
        "family": "tabular_mlp",
        "objective": "next_close_return_regression",
        "entrypoint": "build_model(input_shape, config)",
    }
