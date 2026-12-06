from carla_dqn.config import RewardConfig
from carla_dqn.reward import RewardInputs, compute_reward

CFG = RewardConfig()


def _reward(**kwargs) -> float:
    defaults = dict(speed_kmh=60.0, collided=False)
    defaults.update(kwargs)
    return compute_reward(RewardInputs(**defaults), CFG)


def test_collision_gets_penalty_and_nothing_else():
    assert _reward(collided=True, speed_kmh=90.0, distance_delta_m=5.0) == CFG.collision_penalty


def test_slow_driving_scores_lower_than_fast_driving():
    assert _reward(speed_kmh=10.0) < _reward(speed_kmh=CFG.min_speed_kmh)


def test_progress_is_rewarded():
    assert _reward(distance_delta_m=1.0) > _reward(distance_delta_m=0.0)


def test_staying_centred_beats_hugging_the_lane_edge():
    centred = _reward(lane_offset_m=0.0, lane_half_width_m=1.75)
    edge = _reward(lane_offset_m=1.75, lane_half_width_m=1.75)
    assert centred > edge


def test_lane_centre_penalty_is_capped_at_the_edge():
    at_edge = _reward(lane_offset_m=1.75, lane_half_width_m=1.75)
    far_outside = _reward(lane_offset_m=10.0, lane_half_width_m=1.75)
    assert at_edge == far_outside


def test_lane_invasion_is_penalised():
    assert _reward(lane_invasions=1) == _reward() - CFG.lane_invasion_penalty


def test_jerky_steering_is_penalised():
    smooth = _reward(steer=0.0, prev_steer=0.0)
    jerky = _reward(steer=1.0, prev_steer=-1.0)
    assert jerky == smooth - CFG.steering_change_penalty * 2.0
