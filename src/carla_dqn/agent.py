"""Deep Q-Network agent: online network, target network and replay memory."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from tensorflow import keras

from .config import Config
from .models import build_model
from .replay_buffer import ReplayBuffer


class DQNAgent:
    """Learns Q-values with experience replay and a periodically synced target network.

    Acting (``get_qs``) happens on the main thread and learning (``train_step``) on a
    background thread, so both take ``self._lock`` before touching the Keras models.
    """

    def __init__(self, cfg: Config, seed: Optional[int] = None) -> None:
        self.cfg = cfg
        self.n_actions = cfg.env.n_actions
        shape = cfg.observation_shape
        self.model = build_model(cfg.model, shape, self.n_actions)
        self.target_model = build_model(cfg.model, shape, self.n_actions)
        self.target_model.set_weights(self.model.get_weights())
        self.memory = ReplayBuffer(cfg.agent.replay_memory_size, seed=seed)
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- acting
    def get_qs(self, state: np.ndarray) -> np.ndarray:
        """Q-values for a single ``uint8`` frame."""
        batch = np.expand_dims(state, axis=0).astype(np.float32) / 255.0
        with self._lock:
            return self.model(batch, training=False).numpy()[0]

    def remember(
        self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool
    ) -> None:
        self.memory.add(state, action, reward, next_state, done)

    # --------------------------------------------------------------- learning
    def train_step(self) -> Optional[float]:
        """Run one gradient step on a random minibatch. Returns the loss, or ``None`` if the
        replay memory does not yet hold enough transitions."""
        acfg = self.cfg.agent
        if len(self.memory) < acfg.min_replay_memory_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(acfg.batch_size)
        states = states.astype(np.float32) / 255.0
        next_states = next_states.astype(np.float32) / 255.0

        with self._lock:
            current_qs = self.model(states, training=False).numpy()
            future_qs = self.target_model(next_states, training=False).numpy()

            # Bellman target: r + gamma * max_a' Q_target(s', a'); just r on terminal steps.
            targets = rewards + (1.0 - dones) * acfg.discount * future_qs.max(axis=1)
            current_qs[np.arange(len(actions)), actions] = targets

            loss = self.model.train_on_batch(states, current_qs)
        return float(loss)

    def sync_target(self) -> None:
        """Copy the online network's weights into the target network."""
        with self._lock:
            self.target_model.set_weights(self.model.get_weights())

    def warmup(self) -> None:
        """Trigger TensorFlow's one-time graph building before real-time use.

        The training step uses the model's own predictions as targets, so it leaves the
        weights unchanged.
        """
        dummy = np.zeros((1, *self.cfg.observation_shape), dtype=np.float32)
        with self._lock:
            prediction = self.model(dummy, training=False).numpy()
            self.model.train_on_batch(dummy, prediction)
            self.target_model(dummy, training=False)

    # ------------------------------------------------------------ persistence
    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self.model.save(path)
        return path

    @staticmethod
    def load_model(path: Union[str, Path]) -> Tuple[keras.Model, int]:
        """Load a saved Q-network for inference. Returns ``(model, n_actions)``."""
        model = keras.models.load_model(path)
        return model, int(model.output_shape[-1])
