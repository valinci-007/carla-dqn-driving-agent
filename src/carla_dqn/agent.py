"""Deep Q-Network agent: online network, target network and replay memory."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from tensorflow import keras

from .config import Config
from .models import build_model
from .replay_buffer import ReplayBuffer


class DQNAgent:
    """Learns Q-values with experience replay, a target network and (optionally) Double DQN.

    Acting (``get_qs``) and learning (``train_step``) both run on the calling thread, one
    after the other, which keeps runs repeatable for a given seed.
    """

    def __init__(self, cfg: Config, seed: Optional[int] = None) -> None:
        self.cfg = cfg
        self.n_actions = cfg.env.n_actions
        shape = cfg.observation_shape
        self.model = build_model(cfg.model, shape, self.n_actions)
        self.target_model = build_model(cfg.model, shape, self.n_actions)
        self.target_model.set_weights(self.model.get_weights())
        self.memory = ReplayBuffer(cfg.agent.replay_memory_size, seed=seed)

    # ----------------------------------------------------------------- acting
    def get_qs(self, state: np.ndarray) -> np.ndarray:
        """Q-values for a single ``uint8`` observation."""
        batch = np.expand_dims(state, axis=0).astype(np.float32) / 255.0
        return self.model(batch, training=False).numpy()[0]

    def remember(
        self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        """Store a transition. ``terminated`` is True only for a real episode end (a crash),
        not for a time-limit cut-off, so value is still bootstrapped after a timeout."""
        self.memory.add(state, action, reward, next_state, terminated)

    # --------------------------------------------------------------- learning
    def train_step(self) -> Optional[float]:
        """Run one gradient step on a random minibatch. Returns the loss, or ``None`` if the
        replay memory does not yet hold enough transitions."""
        acfg = self.cfg.agent
        if len(self.memory) < acfg.min_replay_memory_size:
            return None

        states, actions, rewards, next_states, terminals = self.memory.sample(acfg.batch_size)
        states = states.astype(np.float32) / 255.0
        next_states = next_states.astype(np.float32) / 255.0
        rows = np.arange(len(actions))

        q_values = self.model(states, training=False).numpy().copy()
        next_target_qs = self.target_model(next_states, training=False).numpy()
        if acfg.double_dqn:
            # Double DQN: the online network picks the next action, the target network scores it.
            # This reduces the over-estimation of Q-values that plain DQN suffers from.
            best_next = np.argmax(self.model(next_states, training=False).numpy(), axis=1)
            future = next_target_qs[rows, best_next]
        else:
            future = next_target_qs.max(axis=1)

        # Bellman target: r + gamma * future value; just r when the episode really ended.
        targets = rewards + (1.0 - terminals) * acfg.discount * future
        q_values[rows, actions] = targets
        return float(self.model.train_on_batch(states, q_values))

    def sync_target(self) -> None:
        """Copy the online network's weights into the target network."""
        self.target_model.set_weights(self.model.get_weights())

    def warmup(self) -> None:
        """Trigger TensorFlow's one-time graph building before the first real step.

        The training step uses the model's own predictions as targets, so it leaves the
        weights unchanged.
        """
        dummy = np.zeros((1, *self.cfg.observation_shape), dtype=np.float32)
        prediction = self.model(dummy, training=False).numpy()
        self.model.train_on_batch(dummy, prediction)
        self.target_model(dummy, training=False)

    # ------------------------------------------------------------ persistence
    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)
        return path

    @staticmethod
    def load_model(path: Union[str, Path]) -> Tuple[keras.Model, int]:
        """Load a saved Q-network for inference. Returns ``(model, n_actions)``."""
        model = keras.models.load_model(path)
        return model, int(model.output_shape[-1])
