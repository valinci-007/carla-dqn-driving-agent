"""Reward function for the driving task.

This is the one place to change what the agent is trained to do. It is a pure
function (no CARLA or TensorFlow needed), so it is easy to unit test and tweak.
To use a new signal, compute it in ``CarlaEnv.step()``, add it to ``RewardInputs``
and use it in ``compute_reward``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import RewardConfig


@dataclass(frozen=True)
class RewardInputs:
    """Everything the reward may depend on, measured for one environment step."""

    speed_kmh: float
    collided: bool
    distance_delta_m: float = 0.0     # distance driven during this step
    lane_offset_m: float = 0.0        # distance from the centre of the current lane
    lane_half_width_m: float = 1.75   # half the width of the current lane
    lane_invasions: int = 0           # lane-marking crossings during this step
    steer: float = 0.0                # steering applied this step, in [-1, 1]
    prev_steer: float = 0.0           # steering applied on the previous step


def compute_reward(inputs: RewardInputs, cfg: RewardConfig) -> float:
    """Return the reward for one environment step.

    * Collision: a large penalty (the episode also ends); nothing else is added.
    * Speed: a small reward at or above ``min_speed_kmh``, a small penalty below it.
    * Progress: reward proportional to the distance driven this step.
    * Lane keeping: penalty growing from 0 (lane centre) to ``lane_center_weight`` (lane edge).
    * Lane invasion: a fixed penalty on steps where a lane marking was crossed.
    * Smoothness: penalty proportional to how much the steering changed since last step.
    """
    if inputs.collided:
        return cfg.collision_penalty

    reward = cfg.fast_reward if inputs.speed_kmh >= cfg.min_speed_kmh else cfg.slow_penalty
    reward += cfg.progress_weight * inputs.distance_delta_m

    off_centre = min(1.0, inputs.lane_offset_m / max(inputs.lane_half_width_m, 1e-6))
    reward -= cfg.lane_center_weight * off_centre

    if inputs.lane_invasions > 0:
        reward -= cfg.lane_invasion_penalty

    reward -= cfg.steering_change_penalty * abs(inputs.steer - inputs.prev_steer)
    return reward
