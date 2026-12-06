"""Reward function for the driving task.

This is the one place to change what the agent is trained to do. It is a pure
function (no CARLA or TensorFlow needed), so it is easy to unit test and tweak.
"""

from __future__ import annotations

from .config import RewardConfig


def compute_reward(speed_kmh: float, collided: bool, cfg: RewardConfig) -> float:
    """Return the reward for one environment step.

    * Collision: a large penalty (the episode also ends).
    * Driving slower than ``min_speed_kmh``: a small penalty, to discourage idling.
    * Driving at or above ``min_speed_kmh``: a small reward.
    """
    if collided:
        return cfg.collision_penalty
    if speed_kmh < cfg.min_speed_kmh:
        return cfg.slow_penalty
    return cfg.fast_reward
