"""Training loop: act in CARLA, store transitions, and learn every few steps."""

from __future__ import annotations

import logging
import random
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import tensorflow as tf
import yaml
from tqdm import tqdm

from .agent import DQNAgent
from .config import Config
from .environment import CarlaEnv
from .metrics import EpisodeResult
from .utils import EpsilonSchedule, configure_gpu, set_seed

logger = logging.getLogger(__name__)


class Trainer:
    """Plays episodes with an epsilon-greedy policy and trains the agent while playing.

    Learning happens in the same loop as acting (one gradient step every
    ``train_every_steps`` environment steps). Because the simulator is synchronous, it
    simply waits while the network trains, so the acting/learning ratio is exactly the
    same on every machine.
    """

    def __init__(self, cfg: Config, env: CarlaEnv, agent: DQNAgent, rng: random.Random) -> None:
        self.cfg = cfg
        self.env = env
        self.agent = agent
        self.rng = rng
        self.total_steps = 0

    def run_episode(self, epsilon: float) -> EpisodeResult:
        env, agent = self.env, self.agent
        obs = env.reset()
        total_reward = 0.0
        steps = 0
        losses: List[float] = []
        info = {}

        while True:
            if self.rng.random() > epsilon:
                action = int(np.argmax(agent.get_qs(obs)))
            else:
                action = self.rng.randrange(env.n_actions)

            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.remember(obs, action, reward, next_obs, terminated)
            obs = next_obs
            total_reward += reward
            steps += 1
            self.total_steps += 1

            if self.total_steps % self.cfg.training.train_every_steps == 0:
                loss = agent.train_step()
                if loss is not None:
                    losses.append(loss)

            if terminated or truncated:
                break

        env.destroy_actors()
        return EpisodeResult(
            reward=total_reward,
            steps=steps,
            duration_s=steps * env.dt,
            distance_m=info["distance_m"],
            collided=info["collided"],
            lane_invasions=info["lane_invasions"],
            mean_loss=sum(losses) / len(losses) if losses else None,
        )


def run_training(cfg: Config) -> Optional[Path]:
    """Train an agent in CARLA. Returns the path of the final saved model, if any."""
    tcfg = cfg.training
    run_name = f"{cfg.model.architecture}-{int(time.time())}"
    models_dir = Path(tcfg.models_dir)
    log_dir = Path(tcfg.logs_dir) / run_name
    models_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")

    set_seed(tcfg.seed)
    configure_gpu()
    rng = random.Random(tcfg.seed)

    env = CarlaEnv(cfg, seed=tcfg.seed)
    agent = DQNAgent(cfg, seed=tcfg.seed)
    agent.warmup()
    trainer = Trainer(cfg, env, agent, rng)
    writer = tf.summary.create_file_writer(str(log_dir))
    epsilon = EpsilonSchedule(tcfg.epsilon_start, tcfg.epsilon_decay, tcfg.epsilon_min)

    results: List[EpisodeResult] = []
    best_avg = float("-inf")
    final_path: Optional[Path] = None
    logger.info("Starting run %s (%d episodes)", run_name, tcfg.episodes)

    try:
        for episode in tqdm(range(1, tcfg.episodes + 1), unit="episode"):
            result = trainer.run_episode(epsilon.value)
            results.append(result)

            with writer.as_default():
                tf.summary.scalar("episode/reward", result.reward, step=episode)
                tf.summary.scalar("episode/steps", result.steps, step=episode)
                tf.summary.scalar("episode/distance_m", result.distance_m, step=episode)
                tf.summary.scalar("episode/lane_invasions", result.lane_invasions, step=episode)
                tf.summary.scalar("episode/collided", float(result.collided), step=episode)
                tf.summary.scalar("train/epsilon", epsilon.value, step=episode)
                if result.mean_loss is not None:
                    tf.summary.scalar("train/loss", result.mean_loss, step=episode)

            if episode % cfg.agent.target_update_every_episodes == 0:
                agent.sync_target()

            if episode % tcfg.aggregate_stats_every == 0 or episode == 1:
                window = results[-tcfg.aggregate_stats_every:]
                avg = sum(r.reward for r in window) / len(window)
                collision_rate = sum(r.collided for r in window) / len(window)
                mean_distance = sum(r.distance_m for r in window) / len(window)
                with writer.as_default():
                    tf.summary.scalar("window/reward_avg", avg, step=episode)
                    tf.summary.scalar("window/reward_min", min(r.reward for r in window), step=episode)
                    tf.summary.scalar("window/reward_max", max(r.reward for r in window), step=episode)
                    tf.summary.scalar("window/collision_rate", collision_rate, step=episode)
                    tf.summary.scalar("window/distance_m", mean_distance, step=episode)
                logger.info(
                    "episode %d: avg reward=%.1f collisions=%.0f%% distance=%.0f m eps=%.3f",
                    episode, avg, collision_rate * 100, mean_distance, epsilon.value,
                )

                if avg > best_avg:
                    best_avg = avg
                    best_path = agent.save(models_dir / f"{run_name}-best.keras")
                    logger.info("New best average reward %.1f -> saved %s", avg, best_path)

            epsilon.step()
    except KeyboardInterrupt:
        logger.warning("Interrupted; saving the current model before exiting")
    finally:
        env.close()
        if results:
            final_path = agent.save(models_dir / f"{run_name}-final.keras")
            logger.info("Saved final model to %s", final_path)
        writer.close()
    return final_path
