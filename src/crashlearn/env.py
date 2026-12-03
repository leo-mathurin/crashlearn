"""Gymnasium wrapper around the vendored simulator (E-14).

One learning car (`ego_id`) per env; the other cars, if any, are driven by `opponent_policy`.
The simulator is a process-wide singleton: a single env may be open per process, so
vectorize with `SubprocVecEnv`, never `DummyVecEnv`.

Episode ends, decided here since the simulator has no `done`:
- terminated: the ego car is FINISHED (3 laps) or DNF (stagnation: < 1 m in 10 s, or off the
  tolerated track corridor). A wall or vehicle contact alone never ends the episode.
- truncated: `max_episode_steps` decisions (20 Hz) reached first.

Reward: `RaceReward` (E-15, docs/mdp.md); its separate terms are in `info["reward_terms"]`.

Observation: `features.build_features` (E-16, docs/features.md), 126 floats in [-1, 1], the
same in solo and with opponents.
Action: two floats in [-1, 1], mapped affinely to target speed [-2, 10] m/s and steering
[-0.4189, 0.4189] rad.

Friction and LiDAR noise: the official simulator pins them (friction 1.0, noise ±0.1 %, `TODO`
upstream). `friction` and `lidar_noise` override them from our side for a whole episode,
`vendor/` untouched; `None` keeps the official behaviour. `weather` changes both during the
episode, as the tournament does (E-23, `crashlearn.weather`).

Track randomization (E-60): with `track_variants` > 0, that share of episodes drawn on a train
track runs on a modified version of it instead (`crashlearn.variants`). Maps may also name a
variant or a new track directly, such as `Sochi@mirror` or `Norisring`.
"""

from collections.abc import Callable, Sequence
from typing import Any, cast

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from crashlearn import (
    MAX_DECISIONS,
    active_simulator,
    add_simulator_to_path,
    engine_seed,
    features,
    variants,
)
from crashlearn.reward import STATUS_ACTIVE, STATUS_DNF, STATUS_FINISHED, RaceReward, RewardConfig
from crashlearn.tracks import random_train_variant, train_tracks
from crashlearn.weather import Segment, WeatherConfig, schedule

add_simulator_to_path()
import env_simulation as sim  # noqa: E402

variants.install()  # set_map also loads the modified tracks of E-60

SPEED_MIN = -2.0
SPEED_MAX = features.SPEED_MAX
STEER_MAX = features.STEER_MAX
LIDAR_RAYS = features.LIDAR_RAYS
OBS_SIZE = features.FEATURE_SIZE

__all__ = ["STATUS_ACTIVE", "STATUS_DNF", "STATUS_FINISHED", "CrashLearnEnv"]


def set_offtrack_margin(margin_m: float) -> None:
    """Set the vendor module's margin, which its off-track check reads on each step."""
    vars(sim)["_OFFTRACK_MARGIN_M"] = margin_m


# raw simulator obs of one opponent car -> (target_speed m/s, steering rad)
OpponentPolicy = Callable[[dict], tuple[float, float]]
# fixed value, or (low, high) sampled uniformly at each reset
Setting = float | tuple[float, float] | None
# Seeds the weather schedule apart from the LiDAR noise stream of the same episode.
WEATHER_STREAM = 23

_open_env: "CrashLearnEnv | None" = None


def action_to_controls(action: np.ndarray) -> tuple[float, float]:
    """Map a normalized action in [-1, 1]^2 to (target_speed m/s, steering rad)."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    speed = SPEED_MIN + (a[0] + 1.0) * 0.5 * (SPEED_MAX - SPEED_MIN)
    return float(speed), float(a[1] * STEER_MAX)


def controls_to_action(speed: float, steering: float) -> np.ndarray:
    """Inverse of action_to_controls, for scripted drivers run through the env."""
    a0 = 2.0 * (speed - SPEED_MIN) / (SPEED_MAX - SPEED_MIN) - 1.0
    return np.clip([a0, steering / STEER_MAX], -1.0, 1.0).astype(np.float32)


def _sample(setting: Setting, rng: np.random.Generator) -> float | None:
    if setting is None or isinstance(setting, int | float):
        return setting
    low, high = setting
    return float(rng.uniform(low, high))


class CrashLearnEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        num_cars: int = 1,
        maps: str | Sequence[str] | None = None,
        ego_id: int = 0,
        max_episode_steps: int = MAX_DECISIONS,
        reward_config: RewardConfig | None = None,
        opponent_policy: OpponentPolicy | None = None,
        friction: Setting = None,
        lidar_noise: Setting = None,
        max_speed: float = SPEED_MAX,
        random_start: bool = False,
        weather: WeatherConfig | None = None,
        track_variants: float = 0.0,
    ):
        global _open_env
        if _open_env is not None:
            raise RuntimeError("the simulator is a process-wide singleton: close the open env")
        if not 1 <= num_cars <= sim._MAX_SLOTS:
            raise ValueError(f"num_cars must be in [1, {sim._MAX_SLOTS}], got {num_cars}")
        if not 0 <= ego_id < num_cars:
            raise ValueError(f"ego_id must be in [0, {num_cars}), got {ego_id}")
        if not 0 < max_speed <= SPEED_MAX:
            raise ValueError(f"max_speed must be in (0, {SPEED_MAX}]")
        if random_start and num_cars != 1:
            raise ValueError("random_start is only supported for solo training")
        if not 0.0 <= track_variants <= 1.0:
            raise ValueError("track_variants is a share of episodes, in [0, 1]")
        if weather is not None and (friction is not None or lidar_noise is not None):
            raise ValueError("weather replaces the friction and lidar_noise overrides")

        self.num_cars = num_cars
        self.maps = (maps,) if isinstance(maps, str) else tuple(maps or train_tracks())
        for name in filter(variants.is_variant, self.maps):
            variants.parse_name(name)  # raises on an unknown base or kind
        official = {name for name in self.maps if not variants.is_generated(name)}
        unknown = official - set(sim.get_available_maps()) - {"example"}
        if unknown:
            raise ValueError(f"unknown maps: {sorted(unknown)}")
        self.ego_id = ego_id
        self.max_episode_steps = max_episode_steps
        self.reward = RaceReward(reward_config)
        self.opponent_policy = opponent_policy
        self.friction = friction
        self.lidar_noise = lidar_noise
        self.max_speed = max_speed
        self.random_start = random_start
        self.track_variants = track_variants
        self.weather = weather

        self.observation_space = spaces.Box(-1.0, 1.0, (OBS_SIZE,), dtype=np.float32)
        upper = controls_to_action(max_speed, STEER_MAX)
        self.action_space = spaces.Box(-np.ones(2, dtype=np.float32), upper, dtype=np.float32)

        self._noise_rng = np.random.default_rng()
        self._episode_noise: float | None = None
        self._episode_friction: float | None = None
        self._segments: list[Segment] = []
        self._steps = 0
        self._map: str | None = None
        _open_env = self

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}

        name = options.get("map") or self.maps[int(self.np_random.integers(len(self.maps)))]
        # E-60 track randomization: no draw at all when off, so older seeds replay unchanged
        drawn = False
        if "map" not in options and self.track_variants and name in train_tracks():
            if self.np_random.random() < self.track_variants:
                name, drawn = random_train_variant(name, self.np_random), True
        try:
            sim.set_map(name)
        except variants.UndrivableVariant:
            # only a randomized draw falls back; a variant asked by name fails loudly
            if not drawn:
                raise
            name = name.partition("@")[0]  # no drivable draw (IMS has no bend): the base
            sim.set_map(name)
        self._map = name

        # One seed per episode from np_random: seeding once makes every later episode
        # replayable. It rebuilds the engine (a few ms) and re-arms its noise stream.
        episode_seed = engine_seed(self.np_random)
        if self.random_start:
            points = sim._get_sim()._waypoints[:, :2]
            index = int(self.np_random.integers(len(points) - 1))
            tangent = points[index + 1] - points[index]
            heading = float(np.arctan2(tangent[1], tangent[0]) + self.np_random.uniform(-0.1, 0.1))
            normal = np.array([-np.sin(heading), np.cos(heading)])
            # Cancel car 0's native grid offset, then add a small training perturbation.
            origin = (
                points[index] + (sim._GRID_LAT_M / 2 + self.np_random.uniform(-0.2, 0.2)) * normal
            )
            original = sim._MAP_SX, sim._MAP_SY, sim._MAP_STHETA
            try:
                sim._MAP_SX, sim._MAP_SY, sim._MAP_STHETA = *origin, heading
                sim.reset(self.num_cars, seed=episode_seed)
            finally:
                sim._MAP_SX, sim._MAP_SY, sim._MAP_STHETA = original
        else:
            sim.reset(self.num_cars, seed=episode_seed)
        self._noise_rng = np.random.default_rng(episode_seed)

        # options["weather"]: a config, or the segments of a fixed race (evaluation)
        weather = options.get("weather", self.weather)
        if isinstance(weather, WeatherConfig):
            rng = np.random.default_rng([episode_seed, WEATHER_STREAM])
            weather = schedule(weather, rng, self.max_episode_steps)
        self._segments = list(weather or [])
        self._steps = 0
        if self._segments:
            self._apply_segment(self._segments[0])
        else:
            friction = _sample(options.get("friction", self.friction), self.np_random)
            self._episode_noise = _sample(
                options.get("lidar_noise", self.lidar_noise), self.np_random
            )
            self._episode_friction = None
            if friction is not None:
                self._apply_friction(friction)
        # The simulator keeps the last step's noise across reset: without this, the first
        # obs of an episode would depend on the previous one. None = noiseless, as in a
        # fresh process.
        sim._get_sim()._last_scan_noise = self._draw_noise()

        self.reward.reset(track_length_m=sim._get_sim()._total_arc)
        self._reward_terms: dict[str, float] = {}

        raw = sim.get_obs(self.ego_id)
        return features.build_features(raw), self._info(raw, sim.get_step_info())

    def step(self, action):
        action_space = cast(spaces.Box, self.action_space)
        clipped = np.clip(np.asarray(action, dtype=np.float64), action_space.low, action_space.high)
        speed, steering = action_to_controls(clipped)
        speed = min(speed, self.max_speed)
        # a segment holds from its first decision: the change applies before the step
        if len(self._segments) > 1:
            current = [s for s in self._segments if s.start_step <= self._steps][-1]
            if current.start_step == self._steps:
                self._apply_segment(current)
        self._steps += 1
        sim.apply_action(self.ego_id, speed, steering)
        if self.opponent_policy is not None:
            for car in range(self.num_cars):
                if car != self.ego_id:
                    sim.apply_action(car, *self.opponent_policy(sim.get_obs(car)))
        sim.simulation_step()
        if self._episode_noise is not None:
            sim._get_sim()._last_scan_noise = self._draw_noise()

        raw = sim.get_obs(self.ego_id)
        step_info = sim.get_step_info()
        reward, self._reward_terms = self.reward(raw, step_info, self.ego_id, clipped)
        terminated = step_info["agent_status"][self.ego_id] != STATUS_ACTIVE
        truncated = not terminated and step_info["step_count"] >= self.max_episode_steps
        return (
            features.build_features(raw),
            reward,
            terminated,
            truncated,
            self._info(raw, step_info),
        )

    def close(self):
        global _open_env
        if _open_env is self:
            sim.close()
            _open_env = None

    def _apply_friction(self, mu: float) -> None:
        # upstream _update_friction never re-applies mu: it holds until the next change.
        # `_friction` is what get_step_info() reports as friction_current.
        active_simulator().update_params(dict(sim._PARAMS, mu=mu), agent_idx=-1)
        sim._get_sim()._friction = mu
        self._episode_friction = mu

    def _apply_segment(self, segment: Segment) -> None:
        self._apply_friction(segment.friction)
        self._episode_noise = segment.lidar_noise

    def _draw_noise(self) -> np.ndarray | None:
        if self._episode_noise is None:
            return None
        h = self._episode_noise
        return self._noise_rng.uniform(-h, h, size=LIDAR_RAYS)

    def _info(self, raw: dict, step_info: dict) -> dict:
        i = self.ego_id
        return {
            "map": self._map,
            "step_count": step_info["step_count"],
            "status": step_info["agent_status"][i],
            "lap_count": raw["lap_count"],
            "lap_complete": step_info["lap_complete"][i],
            "progress_delta": step_info["progress_delta"][i],
            "wall_contact": step_info["collisions"]["wall"][i],
            "vehicle_contact": step_info["collisions"]["vehicle"][i],
            "rank": step_info["ranks"][i],
            "friction": self._episode_friction,
            "lidar_noise": self._episode_noise,
            "track_length_m": self.reward.track_length_m,
            "reward_terms": self._reward_terms,
            "raw_obs": raw,
            "step_info": step_info,
        }
