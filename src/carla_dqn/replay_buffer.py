"""Thread-safe experience replay buffer."""

from __future__ import annotations

import random
import threading
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np

Batch = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class ReplayBuffer:
    """Fixed-size FIFO store of ``(state, action, reward, next_state, terminated)`` transitions.

    The environment thread adds transitions while a background thread samples
    them, so every access goes through a lock. States are kept as ``uint8`` images
    to save memory; normalisation happens in the agent.
    """

    def __init__(self, capacity: int, seed: Optional[int] = None) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._items: Deque[tuple] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        with self._lock:
            self._items.append((state, action, reward, next_state, terminated))

    def sample(self, batch_size: int) -> Batch:
        """Return a random batch as ``(states, actions, rewards, next_states, terminals)``."""
        with self._lock:
            if len(self._items) < batch_size:
                raise ValueError("Not enough transitions to sample from")
            batch = self._rng.sample(list(self._items), batch_size)
        states, actions, rewards, next_states, terminals = zip(*batch)
        return (
            np.stack(states),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.stack(next_states),
            np.asarray(terminals, dtype=np.float32),
        )
