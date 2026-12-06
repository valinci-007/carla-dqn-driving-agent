"""Typed configuration for the whole project.

Every tunable value lives here as a dataclass with a sensible default. A YAML file
(see ``configs/default.yaml``) overrides the defaults, and individual values can be
overridden again from the command line with dotted keys, e.g. ``training.episodes=50``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, get_type_hints

import yaml

ARCHITECTURES = ("xception", "cnn_64x3")
LOSSES = ("mse", "huber")


@dataclass
class CarlaConfig:
    """How to reach the CARLA server and which vehicle to spawn."""

    host: str = "localhost"
    port: int = 2000
    timeout_s: float = 20.0
    traffic_manager_port: int = 8000
    vehicle_filter: str = "model3"
    spawn_retries: int = 10


@dataclass
class CameraConfig:
    """Front RGB camera attached to the vehicle (capture resolution)."""

    width: int = 640
    height: int = 480
    fov: int = 110
    x: float = 2.5
    z: float = 0.7


@dataclass
class ObservationConfig:
    """What the agent actually sees: the camera frame, shrunk and stacked over time."""

    width: int = 128
    height: int = 96
    grayscale: bool = True
    frame_stack: int = 4

    @property
    def channels(self) -> int:
        return self.frame_stack * (1 if self.grayscale else 3)


@dataclass
class EnvConfig:
    """Simulation timing, episode rules, scenario variety and the discrete action space."""

    # The simulator advances exactly one fixed step per ``env.step()`` (synchronous mode).
    fixed_delta_seconds: float = 0.05
    episode_seconds: float = 10.0          # simulated time, not wall-clock time
    settle_seconds: float = 2.0            # simulated time to let the car land before driving
    camera_timeout_s: float = 10.0
    throttle: float = 1.0
    steer_amount: float = 1.0
    # One entry per discrete action: multiplied by ``steer_amount``.
    # Default: 0 = full left, 1 = straight, 2 = full right.
    steer_actions: List[float] = field(default_factory=lambda: [-1.0, 0.0, 1.0])
    # Scenario variety, to avoid memorising one road in one kind of light.
    n_npc_vehicles: int = 0
    randomize_weather: bool = True
    weather_presets: List[str] = field(
        default_factory=lambda: [
            "ClearNoon", "CloudyNoon", "WetNoon", "SoftRainNoon", "ClearSunset", "CloudySunset",
        ]
    )
    towns: List[str] = field(default_factory=list)   # e.g. ["Town01", "Town03"]; empty = keep map
    town_change_every_episodes: int = 0              # 0 = never reload the map
    # Display / pacing (for watching a run; training should leave these off).
    show_preview: bool = False
    realtime: bool = False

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
    progress_weight: float = 0.5            # reward per metre driven this step
    lane_center_weight: float = 1.0         # max penalty per step at the lane edge
    lane_invasion_penalty: float = 5.0      # per step in which a lane marking was crossed
    steering_change_penalty: float = 0.5    # times |steer - previous steer|


@dataclass
class ModelConfig:
    architecture: str = "cnn_64x3"
    dueling: bool = True
    learning_rate: float = 0.0005
    loss: str = "huber"
    grad_clip_norm: float = 10.0            # 0 disables gradient clipping


@dataclass
class AgentConfig:
    discount: float = 0.99
    double_dqn: bool = True
    replay_memory_size: int = 10_000
    min_replay_memory_size: int = 1_000
    batch_size: int = 32
    target_update_every_episodes: int = 5


@dataclass
class TrainingConfig:
    episodes: int = 500
    epsilon_start: float = 1.0
    epsilon_decay: float = 0.99
    epsilon_min: float = 0.02
    train_every_steps: int = 4              # one gradient step per N environment steps
    aggregate_stats_every: int = 10
    seed: int = 1
    models_dir: str = "models"
    logs_dir: str = "logs"


@dataclass
class Config:
    carla: CarlaConfig = field(default_factory=CarlaConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @property
    def observation_shape(self) -> tuple:
        o = self.observation
        return (o.height, o.width, o.channels)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        """Raise ``ValueError`` for settings that cannot work together."""
        if self.model.architecture not in ARCHITECTURES:
            raise ValueError(
                f"model.architecture must be one of {ARCHITECTURES}, "
                f"got {self.model.architecture!r}"
            )
        if self.model.loss not in LOSSES:
            raise ValueError(f"model.loss must be one of {LOSSES}, got {self.model.loss!r}")
        o = self.observation
        if o.frame_stack < 1 or o.width < 1 or o.height < 1:
            raise ValueError("observation sizes and frame_stack must be >= 1")
        if self.model.architecture == "xception" and min(o.width, o.height) < 71:
            raise ValueError("Xception needs observation width and height of at least 71")
        if self.env.n_actions < 2:
            raise ValueError("env.steer_actions needs at least two actions")
        if not 0.0 < self.env.fixed_delta_seconds <= 0.1:
            raise ValueError("env.fixed_delta_seconds must be in (0, 0.1] for stable physics")
        if self.env.town_change_every_episodes < 0 or self.env.n_npc_vehicles < 0:
            raise ValueError("env.town_change_every_episodes and n_npc_vehicles must be >= 0")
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
        if t.episodes < 1 or t.aggregate_stats_every < 1 or t.train_every_steps < 1:
            raise ValueError(
                "training.episodes, aggregate_stats_every and train_every_steps must be >= 1"
            )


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
