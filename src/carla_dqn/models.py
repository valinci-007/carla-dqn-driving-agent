"""Neural network architectures that map stacked camera frames to one Q-value per action."""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .config import ARCHITECTURES, ModelConfig

InputShape = Tuple[int, int, int]


@keras.utils.register_keras_serializable(package="carla_dqn")
class DuelingCombine(layers.Layer):
    """Combine a state value V and action advantages A into Q = V + A - mean(A).

    Subtracting the mean advantage keeps V and A identifiable.
    """

    def call(self, inputs):
        value, advantage = inputs
        return value + advantage - tf.reduce_mean(advantage, axis=1, keepdims=True)


def _head(features: tf.Tensor, n_actions: int, dueling: bool) -> tf.Tensor:
    if not dueling:
        return layers.Dense(n_actions, activation="linear")(features)
    value = layers.Dense(1, activation="linear", name="state_value")(features)
    advantage = layers.Dense(n_actions, activation="linear", name="advantages")(features)
    return DuelingCombine(name="q_values")([value, advantage])


def _xception_features(input_shape: InputShape) -> Tuple[tf.Tensor, tf.Tensor]:
    # weights=None: the input may have any number of channels (stacked grayscale frames).
    base = keras.applications.Xception(weights=None, include_top=False, input_shape=input_shape)
    return base.input, layers.GlobalAveragePooling2D()(base.output)


def _cnn_features(input_shape: InputShape) -> Tuple[tf.Tensor, tf.Tensor]:
    """Three 64-filter conv blocks with average pooling; much lighter than Xception."""
    inputs = keras.Input(shape=input_shape)
    x = inputs
    for _ in range(3):
        x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
        x = layers.AveragePooling2D(pool_size=(5, 5), strides=(3, 3), padding="same")(x)
    x = layers.Flatten()(x)
    return inputs, layers.Dense(256, activation="relu")(x)


_FEATURES: Dict[str, Callable[[InputShape], Tuple[tf.Tensor, tf.Tensor]]] = {
    "xception": _xception_features,
    "cnn_64x3": _cnn_features,
}
assert set(_FEATURES) == set(ARCHITECTURES)


def build_model(cfg: ModelConfig, input_shape: InputShape, n_actions: int) -> keras.Model:
    """Build and compile a Q-network for ``n_actions`` discrete actions."""
    inputs, features = _FEATURES[cfg.architecture](input_shape)
    outputs = _head(features, n_actions, cfg.dueling)
    model = keras.Model(inputs=inputs, outputs=outputs, name=f"{cfg.architecture}_dqn")

    optimizer_kwargs = {"learning_rate": cfg.learning_rate}
    if cfg.grad_clip_norm > 0:
        optimizer_kwargs["clipnorm"] = cfg.grad_clip_norm
    loss = keras.losses.Huber() if cfg.loss == "huber" else "mse"
    model.compile(loss=loss, optimizer=keras.optimizers.Adam(**optimizer_kwargs))
    return model
