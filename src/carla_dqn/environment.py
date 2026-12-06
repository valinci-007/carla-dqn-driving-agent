"""Gym-style wrapper around the CARLA simulator.

``CarlaEnv`` spawns a car with a front RGB camera, a collision sensor and a lane-invasion
sensor, and exposes ``reset()`` / ``step(action)`` / ``close()``.

The simulator runs in **synchronous mode**: it advances exactly one fixed time step per
``step()`` call, so an episode's length and outcome do not depend on how fast the computer
is. The ``carla`` package is imported lazily so the rest of the project (config, reward,
replay buffer, tests) works without it.
"""

from __future__ import annotations

import glob
import logging
import math
import os
import queue
import random
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import Config
from .observation import FrameProcessor, FrameStack
from .reward import RewardInputs, compute_reward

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
    """Driving environment with a discrete action space (steering choices).

    ``step()`` returns ``(observation, reward, terminated, truncated, info)``:

    * ``terminated``: the episode really ended (a collision). Future reward is zero.
    * ``truncated``: the time limit was reached. The car was fine, so learning should still
      credit the value of the states that would have followed.
    """

    def __init__(self, cfg: Config, seed: Optional[int] = None) -> None:
        self._carla = load_carla()
        self.cfg = cfg
        self._rng = random.Random(seed)
        self._seed = seed

        self.client = self._carla.Client(cfg.carla.host, cfg.carla.port)
        self.client.set_timeout(cfg.carla.timeout_s)
        self.world = self.client.get_world()
        self._original_settings = self.world.get_settings()
        self._traffic_manager = self.client.get_trafficmanager(cfg.carla.traffic_manager_port)
        self._configure_world()

        self._processor = FrameProcessor(cfg.observation)
        self._stack = FrameStack(cfg.observation.frame_stack)

        self.dt = cfg.env.fixed_delta_seconds
        self._settle_ticks = int(round(cfg.env.settle_seconds / self.dt))
        self.max_steps = (
            float("inf") if math.isinf(cfg.env.episode_seconds)
            else int(round(cfg.env.episode_seconds / self.dt))
        )

        self.vehicle = None
        self._actors: List[Any] = []
        self._npcs: List[Any] = []
        self._images: "queue.Queue" = queue.Queue()
        self._event_lock = threading.Lock()
        self._collided = False
        self._lane_events = 0

        self._episodes_started = 0
        self._steps = 0
        self._distance_m = 0.0
        self._lane_invasions_total = 0
        self._prev_steer = 0.0
        self._prev_location = None
        self._last_raw: Optional[np.ndarray] = None

    # ------------------------------------------------------------- properties
    @property
    def observation_shape(self) -> Tuple[int, int, int]:
        return self.cfg.observation_shape

    @property
    def n_actions(self) -> int:
        return self.cfg.env.n_actions

    # ---------------------------------------------------------------- episode
    def reset(self) -> np.ndarray:
        """Start a new episode and return the first observation."""
        self.destroy_actors()
        self._episodes_started += 1
        self._maybe_change_town()
        self._maybe_randomize_weather()
        self._drain_images()

        self.vehicle = self._spawn_vehicle()
        self._actors.append(self.vehicle)
        self._attach_camera()
        self._spawn_npcs()
        self.vehicle.apply_control(self._carla.VehicleControl(throttle=0.0, brake=0.0))

        # Let the car settle on the road first, so landing is not logged as a collision.
        for _ in range(self._settle_ticks):
            self._tick()
        self._attach_collision_sensor()
        self._attach_lane_sensor()
        frame = self._tick()

        with self._event_lock:
            self._collided = False
            self._lane_events = 0
        self._steps = 0
        self._distance_m = 0.0
        self._lane_invasions_total = 0
        self._prev_steer = 0.0
        self._prev_location = self.vehicle.get_location()
        return self._stack.reset(self._processor(frame))

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Apply ``action`` for one simulator step."""
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions}), got {action}")
        started = time.time()
        steer = self.cfg.env.steer_actions[action] * self.cfg.env.steer_amount
        self.vehicle.apply_control(
            self._carla.VehicleControl(throttle=self.cfg.env.throttle, steer=steer)
        )

        frame = self._tick()
        self._steps += 1
        obs = self._stack.push(self._processor(frame))

        location = self.vehicle.get_location()
        distance_delta = math.hypot(
            location.x - self._prev_location.x, location.y - self._prev_location.y
        )
        self._prev_location = location
        self._distance_m += distance_delta

        velocity = self.vehicle.get_velocity()
        speed_kmh = 3.6 * math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)

        waypoint = self.map.get_waypoint(
            location, project_to_road=True, lane_type=self._carla.LaneType.Driving
        )
        lane_offset = math.hypot(
            location.x - waypoint.transform.location.x,
            location.y - waypoint.transform.location.y,
        )

        with self._event_lock:
            collided = self._collided
            lane_events = self._lane_events
            self._lane_events = 0
        self._lane_invasions_total += lane_events

        reward = compute_reward(
            RewardInputs(
                speed_kmh=speed_kmh,
                collided=collided,
                distance_delta_m=distance_delta,
                lane_offset_m=lane_offset,
                lane_half_width_m=waypoint.lane_width / 2.0,
                lane_invasions=lane_events,
                steer=steer,
                prev_steer=self._prev_steer,
            ),
            self.cfg.reward,
        )
        self._prev_steer = steer

        terminated = collided
        truncated = (not terminated) and self._steps >= self.max_steps
        info = {
            "speed_kmh": speed_kmh,
            "lane_offset_m": lane_offset,
            "distance_m": self._distance_m,
            "lane_invasions": self._lane_invasions_total,
            "collided": collided,
            "steps": self._steps,
        }

        if self.cfg.env.show_preview:
            self._show_preview(frame)
        if self.cfg.env.realtime:
            time.sleep(max(0.0, self.dt - (time.time() - started)))
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Destroy all actors and put the simulator back into its original mode."""
        self.destroy_actors()
        try:
            self._traffic_manager.set_synchronous_mode(False)
            self.world.apply_settings(self._original_settings)
        except RuntimeError as exc:
            logger.warning("Could not restore simulator settings: %s", exc)
        if self.cfg.env.show_preview:
            try:
                import cv2

                cv2.destroyAllWindows()
            except Exception:  # preview windows are best-effort
                pass

    def destroy_actors(self) -> None:
        """Stop and remove the vehicle, its sensors and any NPC cars (safe to repeat)."""
        for actor in list(reversed(self._actors)) + self._npcs:
            try:
                if hasattr(actor, "stop"):
                    actor.stop()
                actor.destroy()
            except RuntimeError as exc:
                logger.warning("Could not destroy actor: %s", exc)
        self._actors = []
        self._npcs = []
        self.vehicle = None

    def __enter__(self) -> "CarlaEnv":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # ------------------------------------------------------------------ world
    def _configure_world(self) -> None:
        """(Re)apply synchronous mode and refresh the objects tied to the current map."""
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.cfg.env.fixed_delta_seconds
        self.world.apply_settings(settings)

        self._traffic_manager.set_synchronous_mode(True)
        if self._seed is not None:
            self._traffic_manager.set_random_device_seed(self._seed)

        self.blueprints = self.world.get_blueprint_library()
        self.vehicle_bp = self.blueprints.filter(self.cfg.carla.vehicle_filter)[0]
        self.map = self.world.get_map()
        self.spawn_points = self.map.get_spawn_points()

    def _maybe_change_town(self) -> None:
        env = self.cfg.env
        if not env.towns or env.town_change_every_episodes <= 0:
            return
        if (self._episodes_started - 1) % env.town_change_every_episodes != 0:
            return
        town = self._rng.choice(env.towns)
        if self.map.name.split("/")[-1] != town:
            logger.info("Loading map %s", town)
            self.world = self.client.load_world(town)
            self._configure_world()

    def _maybe_randomize_weather(self) -> None:
        env = self.cfg.env
        if env.randomize_weather and env.weather_presets:
            preset = self._rng.choice(env.weather_presets)
            self.world.set_weather(getattr(self._carla.WeatherParameters, preset))

    def _tick(self) -> np.ndarray:
        """Advance the simulator one step and return that step's camera frame (BGR)."""
        frame_id = self.world.tick()
        while True:
            try:
                image = self._images.get(timeout=self.cfg.env.camera_timeout_s)
            except queue.Empty as exc:
                raise RuntimeError("Timed out waiting for a camera frame from CARLA") from exc
            if image.frame >= frame_id:  # skip stale frames left over from earlier ticks
                break
        cam = self.cfg.camera
        bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((cam.height, cam.width, 4))
        self._last_raw = np.ascontiguousarray(bgra[:, :, :3])
        return self._last_raw

    def _drain_images(self) -> None:
        while True:
            try:
                self._images.get_nowait()
            except queue.Empty:
                return

    # ----------------------------------------------------------------- actors
    def _spawn_vehicle(self):
        for _ in range(self.cfg.carla.spawn_retries):
            point = self._rng.choice(self.spawn_points)
            actor = self.world.try_spawn_actor(self.vehicle_bp, point)
            if actor is not None:
                return actor
        raise RuntimeError(
            f"Could not spawn a vehicle after {self.cfg.carla.spawn_retries} attempts "
            "(spawn points occupied?)"
        )

    def _spawn_npcs(self) -> None:
        wanted = self.cfg.env.n_npc_vehicles
        if wanted <= 0:
            return
        blueprints = [
            bp for bp in self.blueprints.filter("vehicle.*")
            if int(bp.get_attribute("number_of_wheels")) == 4
        ]
        points = list(self.spawn_points)
        self._rng.shuffle(points)
        for point in points:
            if len(self._npcs) >= wanted:
                break
            npc = self.world.try_spawn_actor(self._rng.choice(blueprints), point)
            if npc is not None:  # None means the spot was taken, e.g. by the ego car
                npc.set_autopilot(True, self._traffic_manager.get_port())
                self._npcs.append(npc)

    def _attach_camera(self) -> None:
        cam = self.cfg.camera
        bp = self.blueprints.find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(cam.width))
        bp.set_attribute("image_size_y", str(cam.height))
        bp.set_attribute("fov", str(cam.fov))
        transform = self._carla.Transform(self._carla.Location(x=cam.x, z=cam.z))
        sensor = self.world.spawn_actor(bp, transform, attach_to=self.vehicle)
        self._actors.append(sensor)
        sensor.listen(self._images.put)

    def _attach_collision_sensor(self) -> None:
        bp = self.blueprints.find("sensor.other.collision")
        sensor = self.world.spawn_actor(bp, self._carla.Transform(), attach_to=self.vehicle)
        self._actors.append(sensor)
        sensor.listen(self._on_collision)

    def _attach_lane_sensor(self) -> None:
        bp = self.blueprints.find("sensor.other.lane_invasion")
        sensor = self.world.spawn_actor(bp, self._carla.Transform(), attach_to=self.vehicle)
        self._actors.append(sensor)
        sensor.listen(self._on_lane_invasion)

    def _on_collision(self, event) -> None:
        with self._event_lock:
            self._collided = True

    def _on_lane_invasion(self, event) -> None:
        with self._event_lock:
            self._lane_events += 1

    @staticmethod
    def _show_preview(frame: np.ndarray) -> None:
        import cv2

        cv2.imshow("CARLA camera", frame)
        cv2.waitKey(1)
