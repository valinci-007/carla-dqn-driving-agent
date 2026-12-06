"""Training loop: acting in CARLA on the main thread, learning on a background thread."""

from __future__ import annotations

import logging
import random
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from .agent import DQNAgent
from .config import Config
from .environment import CarlaEnv
from .utils import EpsilonSchedule, configure_gpu, set_seed

logger = logging.getLogger(__name__)


class BackgroundTrainer:
    """Repeatedly calls ``agent.train_step()`` on its own thread."""

    def __init__(self, agent: DQNAgent, idle_sleep_s: float) -> None:
        self._agent = agent
        self._idle_sleep_s = idle_sleep_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="dqn-trainer", daemon=True)
        self.last_loss: Optional[float] = None
        self.error: Optional[BaseException] = None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=30)

    def raise_if_failed(self) -> None:
        if self.error is not None:
            raise RuntimeError("Background trainer crashed") from self.error

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                loss = self._agent.train_step()
                if loss is None:
                    self._stop.wait(self._idle_sleep_s)
                else:
                    self.last_loss = loss
        except BaseException as exc:  # surfaced to the main thread via raise_if_failed()
            logger.exception("Background trainer crashed")
            self.error = exc


def run_episode(
    env: CarlaEnv,
    agent: DQNAgent,
    epsilon: float,
    rng: random.Random,
    random_action_fps: int,
) -> Tuple[float, int]:
    """Play one episode with an epsilon-greedy policy. Returns ``(total_reward, steps)``."""
    state = env.reset()
    total_reward = 0.0
    steps = 0
    done = False
    while not done:
        if rng.random() > epsilon:
            action = int(np.argmax(agent.get_qs(state)))
        else:
            action = rng.randrange(env.n_actions)
            # A random action is instant; pace it like a model prediction would be.
            time.sleep(1.0 / random_action_fps)

        next_state, reward, done, _ = env.step(action)
        agent.remember(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward
        steps += 1
    env.destroy_actors()
    return total_reward, steps


def run_training(cfg: Config) -> Optional[Path]:
    """Train an agent in CARLA. Returns the path of the final saved model, if any."""
    tcfg = cfg.training
    run_name = f"{cfg.model.architecture}-{int(time.time())}"
    models_dir = Path(tcfg.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    set_seed(tcfg.seed)
    configure_gpu()
    rng = random.Random(tcfg.seed)

    env = CarlaEnv(cfg.carla, cfg.camera, cfg.env, cfg.reward)
    agent = DQNAgent(cfg, seed=tcfg.seed)
    agent.warmup()
    writer = tf.summary.create_file_writer(str(Path(tcfg.logs_dir) / run_name))
    trainer = BackgroundTrainer(agent, tcfg.trainer_sleep_s)
    epsilon = EpsilonSchedule(tcfg.epsilon_start, tcfg.epsilon_decay, tcfg.epsilon_min)

    rewards: List[float] = []
    best_avg = float("-inf")
    final_path: Optional[Path] = None
    logger.info("Starting run %s (%d episodes)", run_name, tcfg.episodes)

    trainer.start()
    try:
        for episode in tqdm(range(1, tcfg.episodes + 1), unit="episode"):
            trainer.raise_if_failed()
            reward, steps = run_episode(env, agent, epsilon.value, rng, tcfg.random_action_fps)
            rewards.append(reward)

            with writer.as_default():
                tf.summary.scalar("episode/reward", reward, step=episode)
                tf.summary.scalar("episode/steps", steps, step=episode)
                tf.summary.scalar("train/epsilon", epsilon.value, step=episode)
                if trainer.last_loss is not None:
                    tf.summary.scalar("train/loss", trainer.last_loss, step=episode)

            if episode % cfg.agent.target_update_every_episodes == 0:
                agent.sync_target()

            if episode % tcfg.aggregate_stats_every == 0 or episode == 1:
                window = rewards[-tcfg.aggregate_stats_every:]
                avg, low, high = sum(window) / len(window), min(window), max(window)
                with writer.as_default():
                    tf.summary.scalar("window/reward_avg", avg, step=episode)
                    tf.summary.scalar("window/reward_min", low, step=episode)
                    tf.summary.scalar("window/reward_max", high, step=episode)
                logger.info("episode %d: avg=%.1f min=%.1f max=%.1f eps=%.3f",
                            episode, avg, low, high, epsilon.value)

                if avg >= tcfg.min_avg_reward_to_save and avg > best_avg:
                    best_avg = avg
                    best_path = agent.save(models_dir / f"{run_name}-best.keras")
                    logger.info("New best average reward %.1f -> saved %s", avg, best_path)

            epsilon.step()
    except KeyboardInterrupt:
        logger.warning("Interrupted; saving the current model before exiting")
    finally:
        trainer.stop()
        env.close()
        if rewards:
            final_path = agent.save(models_dir / f"{run_name}-final.keras")
            logger.info("Saved final model to %s", final_path)
        writer.close()
    return final_path
