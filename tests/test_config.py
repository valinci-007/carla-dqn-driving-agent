from pathlib import Path

import pytest

from carla_dqn.config import load_config, parse_overrides

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_default_yaml_loads_and_validates():
    cfg = load_config(DEFAULT_YAML)
    assert cfg.env.n_actions == 3
    assert cfg.observation_shape == (96, 128, 4)   # 4 stacked grayscale frames


def test_colour_frames_triple_the_channels():
    cfg = load_config(DEFAULT_YAML, {"observation.grayscale": False})
    assert cfg.observation_shape == (96, 128, 12)


def test_overrides_are_applied_with_types():
    overrides = parse_overrides(["training.episodes=5", "env.show_preview=true"])
    cfg = load_config(DEFAULT_YAML, overrides)
    assert cfg.training.episodes == 5
    assert cfg.env.show_preview is True


def test_unknown_override_key_is_rejected():
    with pytest.raises(KeyError):
        load_config(None, {"training.no_such_key": 1})


def test_invalid_combination_is_rejected():
    with pytest.raises(ValueError):
        load_config(None, {"agent.batch_size": 5000})


def test_xception_rejects_tiny_observations():
    with pytest.raises(ValueError):
        load_config(None, {"model.architecture": "xception", "observation.width": 64})


def test_config_round_trips_through_dict():
    cfg = load_config(DEFAULT_YAML)
    assert cfg.to_dict()["reward"]["collision_penalty"] == cfg.reward.collision_penalty
