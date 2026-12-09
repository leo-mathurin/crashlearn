"""CrashLearnEnv observations stacked by CarHistory (E-18, docs/results/e-18/README.md).

Kept out of `history.py`, which must stay pure NumPy for the submission `agent.py`. Same
frames as `agent.py` at the tournament: the first one fills the stack, unlike the zeros of
SB3's VecFrameStack. `depth=1` returns the plain features: the reactive baseline uses the same
chain as the driver with a memory.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from crashlearn.history import DEPTH, CarHistory


class HistoryWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, depth: int = DEPTH):
        super().__init__(env)
        self.history = CarHistory(depth)
        shape = env.observation_space.shape
        assert shape is not None
        size = depth * shape[0]
        self.observation_space = spaces.Box(-1.0, 1.0, (size,), dtype=np.float32)

    def reset(self, **kwargs):
        self.history.reset()
        obs, info = self.env.reset(**kwargs)
        return self._stack(obs, info), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._stack(obs, info), reward, terminated, truncated, info

    def _stack(self, obs: np.ndarray, info: dict) -> np.ndarray:
        return self.history.push(info["raw_obs"], info["step_info"], obs)


def holds_decision(step: int | None, repeat: int, held_step: int | None) -> bool:
    """Action repeat (E-24): keep the held command at `step` instead of deciding again.

    The policy decides at the steps that are multiples of `repeat`, as `ActionRepeat`
    trains it; any other situation (no command held, unknown step, a gap) decides now.
    The exported `agent.py` applies the same rule per car.
    """
    return (
        repeat > 1
        and step is not None
        and held_step is not None
        and step % repeat != 0
        and step == held_step + 1
    )


class ActionRepeat(gym.Wrapper):
    """E-24: hold each decision for `repeat` simulator steps, rewards summed.

    Put above `HistoryWrapper`: the history still takes every 20 Hz frame, so the stack seen
    at a decision is the one `agent.py` builds at the tournament, where it is called at
    every step and decides every `repeat` steps. At 20 Hz a single command barely changes
    the speed (+0.47 m/s out of 3, 2026-12-09), so a SAC critic cannot tell speeds apart.
    """

    def __init__(self, env: gym.Env, repeat: int):
        if repeat < 1:
            raise ValueError(f"repeat must be >= 1, got {repeat}")
        super().__init__(env)
        self.repeat = repeat

    def step(self, action):
        total = 0.0
        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        return obs, total, terminated, truncated, info


# friction_current in [0.7, 1.0] mapped to [-1, 1]
FRICTION_CENTER, FRICTION_HALF_RANGE = 0.85, 0.15


def friction_feature(info: dict) -> float:
    friction = info["step_info"]["friction_current"]
    return float(np.clip((friction - FRICTION_CENTER) / FRICTION_HALF_RANGE, -1.0, 1.0))


class FrictionWrapper(gym.Wrapper):
    """E-23 measurement only: appends friction_current, which the tournament info gives.

    Not part of the canonical features: a driver trained with it cannot be exported.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        shape = env.observation_space.shape
        assert shape is not None
        size = shape[0] + 1
        self.observation_space = spaces.Box(-1.0, 1.0, (size,), dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._append(obs, info), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._append(obs, info), reward, terminated, truncated, info

    def _append(self, obs: np.ndarray, info: dict) -> np.ndarray:
        return np.append(obs, np.float32(friction_feature(info)))
