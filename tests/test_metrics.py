import pytest

from carla_dqn.metrics import EpisodeResult, summarize


def _result(distance_m=500.0, collided=False, invasions=0, reward=100.0) -> EpisodeResult:
    return EpisodeResult(reward=reward, steps=200, duration_s=10.0, distance_m=distance_m,
                         collided=collided, lane_invasions=invasions)


def test_summary_rates_per_km():
    summary = summarize([
        _result(distance_m=500.0, collided=True, invasions=2),
        _result(distance_m=1500.0, collided=False, invasions=2),
    ])
    assert summary["episodes"] == 2
    assert summary["total_km"] == pytest.approx(2.0)
    assert summary["collision_rate"] == pytest.approx(0.5)
    assert summary["collisions_per_km"] == pytest.approx(0.5)
    assert summary["lane_invasions_per_km"] == pytest.approx(2.0)
    assert summary["mean_distance_m"] == pytest.approx(1000.0)


def test_per_km_rates_are_none_when_nothing_was_driven():
    summary = summarize([_result(distance_m=0.0, collided=True)])
    assert summary["collisions_per_km"] is None


def test_summarize_rejects_empty_input():
    with pytest.raises(ValueError):
        summarize([])
