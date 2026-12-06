"""Command-line entry points: train, evaluate and a sensor demo."""

from __future__ import annotations

import argparse
import logging
from typing import List, Optional

from .config import load_config, parse_overrides
from .utils import setup_logging

DEFAULT_CONFIG = "configs/default.yaml"


def _base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to a YAML config file")
    parser.add_argument(
        "--set", dest="overrides", action="append", metavar="KEY=VALUE",
        help="Override a config value, e.g. --set training.episodes=50 (repeatable)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    return parser


def train_main(argv: Optional[List[str]] = None) -> None:
    args = _base_parser("Train the DQN driving agent in CARLA.").parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    cfg = load_config(args.config, parse_overrides(args.overrides))

    from .training import run_training  # imported late: pulls in TensorFlow

    run_training(cfg)


def evaluate_main(argv: Optional[List[str]] = None) -> None:
    parser = _base_parser("Evaluate a trained model in CARLA and report driving metrics.")
    parser.add_argument("--model", required=True, help="Path to a saved .keras model")
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes")
    parser.add_argument("--seed", type=int, default=123,
                        help="Seed for spawn points and weather (same seed = same scenarios)")
    parser.add_argument("--preview", action="store_true", help="Show the camera window")
    parser.add_argument("--realtime", action="store_true",
                        help="Slow the simulation to real time so it can be watched")
    parser.add_argument("--no-time-limit", action="store_true",
                        help="Do not end episodes after env.episode_seconds")
    parser.add_argument("--output-dir", default="results", help="Where to write the JSON report")
    args = parser.parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    cfg = load_config(args.config, parse_overrides(args.overrides))

    from .evaluation import run_evaluation

    run_evaluation(
        cfg, args.model, episodes=args.episodes, seed=args.seed, preview=args.preview,
        realtime=args.realtime, no_time_limit=args.no_time_limit, output_dir=args.output_dir,
    )


def demo_main(argv: Optional[List[str]] = None) -> None:
    """Drive straight ahead for a few seconds and show the camera feed (no learning)."""
    parser = _base_parser("Check the CARLA connection, camera and sensors with a simple drive.")
    parser.add_argument("--seconds", type=float, default=10.0,
                        help="How long to drive, in simulated seconds")
    args = parser.parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    cfg = load_config(args.config, parse_overrides(args.overrides))
    cfg.env.show_preview = True
    cfg.env.realtime = True
    cfg.env.episode_seconds = args.seconds

    from .environment import CarlaEnv

    straight = cfg.env.steer_actions.index(0.0) if 0.0 in cfg.env.steer_actions else 0
    log = logging.getLogger(__name__)
    with CarlaEnv(cfg) as env:
        env.reset()
        while True:
            _, reward, terminated, truncated, info = env.step(straight)
            log.info("speed=%.0f km/h lane_offset=%.2f m reward=%.2f",
                     info["speed_kmh"], info["lane_offset_m"], reward)
            if terminated or truncated:
                log.info("Episode ended: %s", info)
                break
