"""Small helpers shared by training and evaluation."""

from __future__ import annotations

import logging
import random
from collections import deque
from typing import Deque

import numpy as np


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow for more repeatable runs."""
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def configure_gpu() -> None:
    """Let TensorFlow grow GPU memory on demand instead of grabbing it all up front."""
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass  # must be set before the GPU is initialised; ignore if too late


class EpsilonSchedule:
    """Exponentially decaying exploration rate, floored at ``minimum``."""

    def __init__(self, start: float, decay: float, minimum: float) -> None:
        self.value = start
        self.decay = decay
        self.minimum = minimum

    def step(self) -> float:
        if self.value > self.minimum:
            self.value = max(self.minimum, self.value * self.decay)
        return self.value


class FpsMeter:
    """Rolling average of frames per second over the last ``window`` frames."""

    def __init__(self, window: int = 60) -> None:
        self._frame_times: Deque[float] = deque(maxlen=window)

    def add(self, frame_seconds: float) -> None:
        self._frame_times.append(frame_seconds)

    @property
    def fps(self) -> float:
        total = sum(self._frame_times)
        return len(self._frame_times) / total if total > 0 else 0.0
