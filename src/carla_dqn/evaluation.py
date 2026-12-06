"""Evaluate a trained model: greedy driving on fixed seeds, with driving-quality metrics."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np

from .agent import DQNAgent
from .config import Config
from .environment import CarlaEnv
from .metrics import EpisodeResult, format_summary, summarize
from .utils import configure_gpu, set_seed

logger = logging.getLogger(__name__)


def run_evaluation(
    cfg: Config,
    model_path: Union[str, Path],
    episodes: int = 20,
    seed: int = 123,
    preview: bool = False,
    realtime: bool = False,
    no_time_limit: bool = False,
    output_dir: Union[str, Path] = "results",
) -> Dict[str, Any]:
    """Drive ``episodes`` episodes with the model's best action and report the metrics.

    The same ``seed`` gives the same spawn points and weather, so two models (or two
    versions of your reward function) can be compared fairly. Results are saved as JSON.
    """
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    configure_gpu()
    set_seed(seed)

    model, n_actions = DQNAgent.load_model(model_path)
    if n_actions != cfg.env.n_actions:
        raise ValueError(
            f"Model has {n_actions} outputs but env.steer_actions defines {cfg.env.n_actions}"
        )
    expected = tuple(cfg.observation_shape)
    if tuple(model.input_shape[1:]) != expected:
        raise ValueError(
            f"Model expects input {tuple(model.input_shape[1:])} but the config produces "
            f"{expected}; use the same observation settings the model was trained with"
        )

    if no_time_limit:
        cfg.env.episode_seconds = float("inf")
    cfg.env.show_preview = preview
    cfg.env.realtime = realtime

    # The first prediction is slow (graph building); do it before driving.
    model(np.zeros((1, *expected), dtype=np.float32), training=False)

    results: List[EpisodeResult] = []
    with CarlaEnv(cfg, seed=seed) as env:
        try:
            for episode in range(1, episodes + 1):
                obs = env.reset()
                total_reward, steps, info, terminated, truncated = 0.0, 0, {}, False, False
                while not (terminated or truncated):
                    batch = np.expand_dims(obs, axis=0).astype(np.float32) / 255.0
                    action = int(np.argmax(model(batch, training=False).numpy()[0]))
                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    steps += 1
                env.destroy_actors()
                results.append(EpisodeResult(
                    reward=total_reward, steps=steps, duration_s=steps * env.dt,
                    distance_m=info["distance_m"], collided=info["collided"],
                    lane_invasions=info["lane_invasions"],
                ))
                logger.info("episode %d/%d: reward=%.1f distance=%.0f m collided=%s",
                            episode, episodes, total_reward, info["distance_m"], info["collided"])
        except KeyboardInterrupt:
            logger.warning("Interrupted; summarising the %d finished episodes", len(results))

    if not results:
        raise RuntimeError("No episodes finished, nothing to report")
    summary = summarize(results)
    for line in format_summary(summary):
        logger.info(line)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"eval-{Path(model_path).stem}-{int(time.time())}.json"
    out_path.write_text(json.dumps({
        "model": str(model_path),
        "seed": seed,
        "summary": summary,
        "episodes": [asdict(r) for r in results],
    }, indent=2), encoding="utf-8")
    logger.info("Saved evaluation results to %s", out_path)
    return summary
