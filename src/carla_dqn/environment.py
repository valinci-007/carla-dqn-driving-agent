"""Gym-style wrapper around the CARLA simulator.

``CarlaEnv`` spawns a car with a front RGB camera and a collision sensor, and exposes
``reset()`` / ``step(action)`` / ``close()``. The ``carla`` package is imported lazily
so the rest of the project (config, reward, replay buffer, tests) works without it.
"""

from __future__ import annotations

import glob
import logging
import math
import os
import random
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import CameraConfig, CarlaConfig, EnvConfig, RewardConfig
from .reward import compute_reward

logger = logging.getLogger(__name__)


def load_carla():
    """Import and return the ``carla`` module.

    Uses the pip-installed package if present. Otherwise falls back to the ``.egg`` /
    ``.whl`` shipped inside a CARLA release, found through the ``CARLA_ROOT`` env var.
    """
    try:
        import carla  # noqa: F401

        return carla
    except ImportError:
        pass

    root = os.environ.get("CARLA_ROOT")
    if root:
        platform = "win-amd64" if os.name == "nt" else "linux-x86_64"
        pattern = os.path.join(
            root, "PythonAPI", "carla", "dist",
            f"carla-*{sys.version_info.major}.{sys.version_info.minor}-{platform}.egg",
        )
        matches = glob.glob(pattern)
        if matches:
            sys.path.append(matches[0])
            import carla  # noqa: F401

            return carla

    raise ImportError(
        "The 'carla' Python package was not found. Install it with `pip install carla` "
        "(version matching your simulator) or set CARLA_ROOT to your CARLA installation."
    )


class CarlaEnv:
    """Driving environment with a discrete action space (steering choices)."""

    def __init__(
        self,
        carla_cfg: CarlaConfig,
        camera_cfg: CameraConfig,
        env_cfg: EnvConfig,
        reward_cfg: RewardConfig,
    ) -> None:
        self._carla = load_carla()
        self.carla_cfg = carla_cfg
        self.camera_cfg = camera_cfg
        self.env_cfg = env_cfg
        self.reward_cfg = reward_cfg

        self.client = self._carla.Client(carla_cfg.host, carla_cfg.port)
        self.client.set_timeout(carla_cfg.timeout_s)
        self.world = self.client.get_world()
        self.blueprints = self.world.get_blueprint_library()
        self.vehicle_bp = self.blueprints.filter(carla_cfg.vehicle_filter)[0]
        self.spawn_points = self.world.get_map().get_spawn_points()

        self.vehicle = None
        self._actors: List[Any] = []
        self._collisions: List[Any] = []
        self._collision_lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_ready = threading.Event()
        self._frame_lock = threading.Lock()
        self._episode_start = 0.0

    # ------------------------------------------------------------- properties
    @property
    def observation_shape(self) -> Tuple[int, int, int]:
        return (self.camera_cfg.height, self.camera_cfg.width, 3)

    @property
    def n_actions(self) -> int:
        return self.env_cfg.n_actions

    # ---------------------------------------------------------------- episode
    def reset(self) -> np.ndarray:
        """Start a new episode and return the first camera frame."""
        self.destroy_actors()
        with self._frame_lock:
            self._frame = None
        self._frame_ready.clear()
        with self._collision_lock:
            self._collisions = []

        self.vehicle = self._spawn_vehicle()
        self._actors.append(self.vehicle)
        self._attach_camera()

        self.vehicle.apply_control(self._carla.VehicleControl(throttle=0.0, brake=0.0))
        # Let the car settle on the road first, so landing is not logged as a collision.
        time.sleep(self.env_cfg.settle_seconds)
        self._attach_collision_sensor()

        if not self._frame_ready.wait(self.env_cfg.camera_timeout_s):
            raise RuntimeError("Timed out waiting for the first camera frame from CARLA")

        self.vehicle.apply_control(self._carla.VehicleControl(throttle=0.0, brake=0.0))
        self._episode_start = time.time()
        return self._latest_frame()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Apply ``action`` and return ``(observation, reward, done, info)``."""
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions}), got {action}")
        steer = self.env_cfg.steer_actions[action] * self.env_cfg.steer_amount
        self.vehicle.apply_control(
            self._carla.VehicleControl(throttle=self.env_cfg.throttle, steer=steer)
        )

        velocity = self.vehicle.get_velocity()
        speed_kmh = 3.6 * math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
        with self._collision_lock:
            collided = len(self._collisions) > 0

        reward = compute_reward(speed_kmh, collided, self.reward_cfg)
        timed_out = time.time() - self._episode_start > self.env_cfg.episode_seconds
        done = collided or timed_out

        obs = self._latest_frame()
        if self.env_cfg.show_preview:
            self._show_preview(obs)
        return obs, reward, done, {
            "speed_kmh": speed_kmh,
            "collided": collided,
            "timed_out": timed_out,
        }

    def close(self) -> None:
        """Destroy all simulator actors created by this environment."""
        self.destroy_actors()
        if self.env_cfg.show_preview:
            try:
                import cv2

                cv2.destroyAllWindows()
            except Exception:  # preview windows are best-effort
                pass

    def destroy_actors(self) -> None:
        """Stop and remove the vehicle and its sensors (safe to call repeatedly)."""
        for actor in reversed(self._actors):
            try:
                if hasattr(actor, "stop"):
                    actor.stop()
                actor.destroy()
            except RuntimeError as exc:
                logger.warning("Could not destroy actor: %s", exc)
        self._actors = []
        self.vehicle = None

    def __enter__(self) -> "CarlaEnv":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # ---------------------------------------------------------------- helpers
    def _spawn_vehicle(self):
        for _ in range(self.carla_cfg.spawn_retries):
            actor = self.world.try_spawn_actor(self.vehicle_bp, random.choice(self.spawn_points))
            if actor is not None:
                return actor
        raise RuntimeError(
            f"Could not spawn a vehicle after {self.carla_cfg.spawn_retries} attempts "
            "(spawn points occupied?)"
        )

    def _attach_camera(self) -> None:
        cam = self.camera_cfg
        bp = self.blueprints.find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(cam.width))
        bp.set_attribute("image_size_y", str(cam.height))
        bp.set_attribute("fov", str(cam.fov))
        transform = self._carla.Transform(self._carla.Location(x=cam.x, z=cam.z))
        sensor = self.world.spawn_actor(bp, transform, attach_to=self.vehicle)
        self._actors.append(sensor)
        sensor.listen(self._on_image)

    def _attach_collision_sensor(self) -> None:
        bp = self.blueprints.find("sensor.other.collision")
        sensor = self.world.spawn_actor(bp, self._carla.Transform(), attach_to=self.vehicle)
        self._actors.append(sensor)
        sensor.listen(self._on_collision)

    def _on_image(self, image) -> None:
        raw = np.frombuffer(image.raw_data, dtype=np.uint8)
        bgra = raw.reshape((self.camera_cfg.height, self.camera_cfg.width, 4))
        frame = bgra[:, :, :3].copy()
        with self._frame_lock:
            self._frame = frame
        self._frame_ready.set()

    def _on_collision(self, event) -> None:
        with self._collision_lock:
            self._collisions.append(event)

    def _latest_frame(self) -> np.ndarray:
        with self._frame_lock:
            if self._frame is None:
                raise RuntimeError("No camera frame available; call reset() first")
            return self._frame

    @staticmethod
    def _show_preview(frame: np.ndarray) -> None:
        import cv2

        cv2.imshow("CARLA camera", frame)
        cv2.waitKey(1)
