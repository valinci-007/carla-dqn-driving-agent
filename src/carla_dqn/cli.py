"""Command-line entry points: train, evaluate and a sensor demo."""

from __future__ import annotations

import argparse
import logging
import time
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
    parser = _base_parser("Drive in CARLA with a trained model.")
    parser.add_argument("--model", required=True, help="Path to a saved .keras model")
    parser.add_argument("--episodes", type=int, default=None,
                        help="Number of episodes (default: run until Ctrl+C)")
    parser.add_argument("--no-time-limit", action="store_true",
                        help="Do not end episodes after env.episode_seconds")
    args = parser.parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    cfg = load_config(args.config, parse_overrides(args.overrides))

    from .evaluation import run_evaluation

    run_evaluation(cfg, args.model, args.episodes, args.no_time_limit)


def demo_main(argv: Optional[List[str]] = None) -> None:
    """Drive straight ahead for a few seconds and show the camera feed (no learning)."""
    parser = _base_parser("Check the CARLA connection and camera with a simple drive.")
    parser.add_argument("--seconds", type=float, default=10.0, help="How long to drive")
    args = parser.parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    cfg = load_config(args.config, parse_overrides(args.overrides))
    cfg.env.show_preview = True

    from .environment import CarlaEnv

    straight = cfg.env.steer_actions.index(0.0) if 0.0 in cfg.env.steer_actions else 0
    with CarlaEnv(cfg.carla, cfg.camera, cfg.env, cfg.reward) as env:
        env.reset()
        end = time.time() + args.seconds
        while time.time() < end:
            _, _, done, info = env.step(straight)
            if done:
                logging.getLogger(__name__).info("Episode ended: %s", info)
                break
