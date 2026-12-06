from carla_dqn.config import RewardConfig
from carla_dqn.reward import compute_reward

CFG = RewardConfig()


def test_collision_gets_penalty_regardless_of_speed():
    assert compute_reward(80.0, True, CFG) == CFG.collision_penalty
    assert compute_reward(0.0, True, CFG) == CFG.collision_penalty


def test_slow_driving_is_penalised():
    assert compute_reward(CFG.min_speed_kmh - 1, False, CFG) == CFG.slow_penalty


def test_fast_driving_is_rewarded():
    assert compute_reward(CFG.min_speed_kmh, False, CFG) == CFG.fast_reward
    assert compute_reward(90.0, False, CFG) == CFG.fast_reward
