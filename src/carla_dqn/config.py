"""Typed configuration for the whole project.

Every tunable value lives here as a dataclass with a sensible default. A YAML file
(see ``configs/default.yaml``) overrides the defaults, and individual values can be
overridden again from the command line with dotted keys, e.g. ``training.episodes=50``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, get_type_hints

import yaml

ARCHITECTURES = ("xception", "cnn_64x3")


@dataclass
class CarlaConfig:
    """How to reach the CARLA server and which vehicle to spawn."""

    host: str = "localhost"
    port: int = 2000
    timeout_s: float = 10.0
    vehicle_filter: str = "model3"
    spawn_retries: int = 10


@dataclass
class CameraConfig:
    """Front RGB camera attached to the vehicle."""

    width: int = 640
    height: int = 480
    fov: int = 110
    x: float = 2.5
    z: float = 0.7


@dataclass
class EnvConfig:
    """Episode rules and the discrete action space."""

    episode_seconds: float = 10.0
    settle_seconds: float = 4.0
    camera_timeout_s: float = 10.0
    throttle: float = 1.0
    steer_amount: float = 1.0
    # One entry per discrete action: multiplied by ``steer_amount``.
    # Default: 0 = full left, 1 = straight, 2 = full right.
    steer_actions: List[float] = field(default_factory=lambda: [-1.0, 0.0, 1.0])
    show_preview: bool = False

    @property
    def n_actions(self) -> int:
        return len(self.steer_actions)


@dataclass
class RewardConfig:
    """Parameters of the reward function in ``carla_dqn/reward.py``."""

    collision_penalty: float = -200.0
    min_speed_kmh: float = 50.0
    slow_penalty: float = -1.0
    fast_reward: float = 1.0


@dataclass
class ModelConfig:
    architecture: str = "xception"
    learning_rate: float = 0.001
    loss: str = "mse"


@dataclass
class AgentConfig:
    discount: float = 0.99
    replay_memory_size: int = 5_000
    min_replay_memory_size: int = 1_000
    batch_size: int = 16
    target_update_every_episodes: int = 5


@dataclass
class TrainingConfig:
    episodes: int = 500
    epsilon_start: float = 1.0
    epsilon_decay: float = 0.99
    epsilon_min: float = 0.001
    random_action_fps: int = 60
    aggregate_stats_every: int = 10
    min_avg_reward_to_save: float = -200.0
    trainer_sleep_s: float = 0.01
    seed: int = 1
    models_dir: str = "models"
    logs_dir: str = "logs"


@dataclass
class Config:
    carla: CarlaConfig = field(default_factory=CarlaConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @property
    def observation_shape(self) -> tuple:
        return (self.camera.height, self.camera.width, 3)

    def validate(self) -> None:
        """Raise ``ValueError`` for settings that cannot work together."""
        if self.model.architecture not in ARCHITECTURES:
            raise ValueError(
                f"model.architecture must be one of {ARCHITECTURES}, "
                f"got {self.model.architecture!r}"
            )
        if self.env.n_actions < 2:
            raise ValueError("env.steer_actions needs at least two actions")
        if not 0.0 < self.agent.discount <= 1.0:
            raise ValueError("agent.discount must be in (0, 1]")
        if self.agent.batch_size > self.agent.min_replay_memory_size:
            raise ValueError("agent.batch_size must not exceed agent.min_replay_memory_size")
        if self.agent.min_replay_memory_size > self.agent.replay_memory_size:
            raise ValueError("agent.min_replay_memory_size must not exceed replay_memory_size")
        t = self.training
        if not 0.0 <= t.epsilon_min <= t.epsilon_start <= 1.0:
            raise ValueError("need 0 <= epsilon_min <= epsilon_start <= 1")
        if not 0.0 < t.epsilon_decay <= 1.0:
            raise ValueError("training.epsilon_decay must be in (0, 1]")
        if t.episodes < 1 or t.aggregate_stats_every < 1:
            raise ValueError("training.episodes and aggregate_stats_every must be >= 1")


def _from_dict(cls: type, data: Dict[str, Any]) -> Any:
    """Recursively build dataclass ``cls`` from a plain dict, rejecting unknown keys."""
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        target = hints[name]
        if is_dataclass(target) and isinstance(value, dict):
            value = _from_dict(target, value)
        kwargs[name] = value
    return cls(**kwargs)


def _set_dotted(cfg: Config, dotted_key: str, value: Any) -> None:
    *parents, leaf = dotted_key.split(".")
    node: Any = cfg
    for name in parents:
        if not hasattr(node, name):
            raise KeyError(f"Unknown config section: {dotted_key}")
        node = getattr(node, name)
    if not hasattr(node, leaf):
        raise KeyError(f"Unknown config key: {dotted_key}")
    setattr(node, leaf, value)


def load_config(
    path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Config:
    """Load defaults, then the YAML file at ``path``, then dotted-key ``overrides``."""
    data: Dict[str, Any] = {}
    if path is not None:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg: Config = _from_dict(Config, data)
    for key, value in (overrides or {}).items():
        _set_dotted(cfg, key, value)
    cfg.validate()
    return cfg


def parse_overrides(pairs: Optional[List[str]]) -> Dict[str, Any]:
    """Turn ``["training.episodes=50", "env.show_preview=true"]`` into a typed dict."""
    result: Dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"Override must look like key=value, got {pair!r}")
        key, raw = pair.split("=", 1)
        result[key.strip()] = yaml.safe_load(raw)
    return result
