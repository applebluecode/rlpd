"""Frame stacking for dictionary pixel observations."""

from __future__ import annotations

import collections

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Dict


class FrameStack(gym.Wrapper):
    def __init__(self, env: gym.Env, num_stack: int, stacking_key: str = "pixels"):
        super().__init__(env)
        self._num_stack = num_stack
        self._stacking_key = stacking_key

        if not isinstance(self.observation_space, Dict):
            raise TypeError("FrameStack requires a Dict observation space.")
        if stacking_key not in self.observation_space.spaces:
            raise KeyError(f"{stacking_key!r} not found in observation space.")

        pixel_obs_space = self.observation_space.spaces[stacking_key]
        # Stack channels along the last axis: (H, W, C, N) -> (H, W, C * N).
        low = np.concatenate([pixel_obs_space.low] * num_stack, axis=-1)
        high = np.concatenate([pixel_obs_space.high] * num_stack, axis=-1)
        new_pixel_obs_space = Box(
            low=low, high=high, dtype=pixel_obs_space.dtype
        )
        spaces = dict(self.observation_space.spaces)
        spaces[stacking_key] = new_pixel_obs_space
        self.observation_space = Dict(spaces)

        self._frames = collections.deque(maxlen=num_stack)

    @property
    def frames(self):
        return np.concatenate(self._frames, axis=-1)

    def _stack(self, observation):
        observation = dict(observation)
        observation[self._stacking_key] = self.frames
        return observation

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._frames.clear()
        for _ in range(self._num_stack):
            self._frames.append(observation[self._stacking_key])
        return self._stack(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._frames.append(observation[self._stacking_key])
        return self._stack(observation), reward, terminated, truncated, info


__all__ = ["FrameStack"]
