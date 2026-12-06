"""Turning raw camera frames into the agent's observation: resize, grayscale, frame stacking."""

from __future__ import annotations

from collections import deque
from typing import Deque

import numpy as np

from .config import ObservationConfig


class FrameProcessor:
    """Shrinks a BGR camera frame and optionally converts it to grayscale."""

    def __init__(self, cfg: ObservationConfig) -> None:
        import cv2  # imported here so FrameStack stays usable without OpenCV

        self._cv2 = cv2
        self._size = (cfg.width, cfg.height)
        self._grayscale = cfg.grayscale

    def __call__(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Return a ``(height, width, channels)`` ``uint8`` image."""
        frame = self._cv2.resize(bgr_frame, self._size, interpolation=self._cv2.INTER_AREA)
        if self._grayscale:
            frame = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2GRAY)[:, :, np.newaxis]
        return frame


class FrameStack:
    """Keeps the last ``size`` frames and joins them along the channel axis.

    A single image carries no motion information. Stacking recent frames lets the
    network infer speed and direction of travel.
    """

    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError("size must be >= 1")
        self._size = size
        self._frames: Deque[np.ndarray] = deque(maxlen=size)

    def reset(self, frame: np.ndarray) -> np.ndarray:
        """Start a new episode: fill the stack with copies of the first frame."""
        self._frames.clear()
        for _ in range(self._size):
            self._frames.append(frame)
        return self.stacked()

    def push(self, frame: np.ndarray) -> np.ndarray:
        """Add the newest frame (dropping the oldest) and return the stacked observation."""
        if not self._frames:
            raise RuntimeError("Call reset() before push()")
        self._frames.append(frame)
        return self.stacked()

    def stacked(self) -> np.ndarray:
        return np.concatenate(list(self._frames), axis=-1)
