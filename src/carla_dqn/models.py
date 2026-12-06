"""Neural network architectures that map a camera frame to one Q-value per action."""

from __future__ import annotations

from typing import Callable, Dict, Tuple

from tensorflow import keras
from tensorflow.keras import layers

from .config import ARCHITECTURES, ModelConfig


def _xception(input_shape: Tuple[int, int, int], n_actions: int) -> keras.Model:
    base = keras.applications.Xception(weights=None, include_top=False, input_shape=input_shape)
    x = layers.GlobalAveragePooling2D()(base.output)
    outputs = layers.Dense(n_actions, activation="linear")(x)
    return keras.Model(inputs=base.input, outputs=outputs, name="xception_dqn")


def _cnn_64x3(input_shape: Tuple[int, int, int], n_actions: int) -> keras.Model:
    """Three 64-filter conv blocks with average pooling; much lighter than Xception."""
    inputs = keras.Input(shape=input_shape)
    x = inputs
    for _ in range(3):
        x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
        x = layers.AveragePooling2D(pool_size=(5, 5), strides=(3, 3), padding="same")(x)
    x = layers.Flatten()(x)
    outputs = layers.Dense(n_actions, activation="linear")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="cnn_64x3_dqn")


_BUILDERS: Dict[str, Callable[[Tuple[int, int, int], int], keras.Model]] = {
    "xception": _xception,
    "cnn_64x3": _cnn_64x3,
}
assert set(_BUILDERS) == set(ARCHITECTURES)


def build_model(
    cfg: ModelConfig, input_shape: Tuple[int, int, int], n_actions: int
) -> keras.Model:
    """Build and compile a Q-network for ``n_actions`` discrete actions."""
    model = _BUILDERS[cfg.architecture](input_shape, n_actions)
    model.compile(loss=cfg.loss, optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate))
    return model
