"""Drive in CARLA with a trained model (greedy policy, no learning)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .agent import DQNAgent
from .config import Config
from .environment import CarlaEnv
from .utils import FpsMeter, configure_gpu

logger = logging.getLogger(__name__)


def run_evaluation(
    cfg: Config,
    model_path: Union[str, Path],
    episodes: Optional[int] = None,
    no_time_limit: bool = False,
) -> None:
    """Run the model for ``episodes`` episodes, or until interrupted if ``episodes`` is None."""
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    configure_gpu()

    model, n_actions = DQNAgent.load_model(model_path)
    if n_actions != cfg.env.n_actions:
        raise ValueError(
            f"Model has {n_actions} outputs but env.steer_actions defines {cfg.env.n_actions}"
        )
    if no_time_limit:
        cfg.env.episode_seconds = float("inf")
    cfg.env.show_preview = True

    fps = FpsMeter()
    # The first prediction is slow (graph building); do it before driving.
    model(np.zeros((1, *cfg.observation_shape), dtype=np.float32), training=False)

    completed = 0
    with CarlaEnv(cfg.carla, cfg.camera, cfg.env, cfg.reward) as env:
        try:
            while episodes is None or completed < episodes:
                logger.info("Starting episode %d", completed + 1)
                state = env.reset()
                done = False
                while not done:
                    started = time.time()
                    batch = np.expand_dims(state, axis=0).astype(np.float32) / 255.0
                    q_values = model(batch, training=False).numpy()[0]
                    action = int(np.argmax(q_values))
                    state, _, done, info = env.step(action)
                    fps.add(time.time() - started)
                    logger.debug("fps=%.1f action=%d q=%s", fps.fps, action, np.round(q_values, 2))
                logger.info("Episode ended (collided=%s, timed_out=%s)",
                            info["collided"], info["timed_out"])
                env.destroy_actors()
                completed += 1
        except KeyboardInterrupt:
            logger.info("Stopped by user")
