"""Convert float64 observations to float32 (gymnasium port)."""

from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Dict


def _convert_space(space: gym.Space) -> gym.Space:
    if isinstance(space, Box):
        dtype = np.float32 if space.dtype == np.float64 else space.dtype
        return Box(
            low=space.low.astype(dtype),
            high=space.high.astype(dtype),
            shape=space.shape,
            dtype=dtype,
        )
    if isinstance(space, Dict):
        return Dict(
            {key: _convert_space(value) for key, value in space.spaces.items()}
        )
    return copy.deepcopy(space)


def _convert_obs(observation):
    if isinstance(observation, np.ndarray):
        if observation.dtype == np.float64:
            return observation.astype(np.float32)
        return observation
    if isinstance(observation, dict):
        return {key: _convert_obs(value) for key, value in observation.items()}
    return observation


class SinglePrecision(gym.ObservationWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.observation_space = _convert_space(copy.deepcopy(env.observation_space))

    def observation(self, observation):
        return _convert_obs(observation)


__all__ = ["SinglePrecision"]
