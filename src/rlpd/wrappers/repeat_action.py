"""Action-repeat wrapper with the gymnasium five-tuple API."""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class RepeatAction(gym.Wrapper):
    def __init__(self, env: gym.Env, action_repeat: int = 4):
        super().__init__(env)
        self._action_repeat = action_repeat

    def step(self, action: np.ndarray):
        total_reward = 0.0
        terminated = False
        truncated = False
        combined_info = {}

        observation = None
        for _ in range(self._action_repeat):
            observation, reward, terminated, truncated, info = self.env.step(
                action
            )
            total_reward += float(reward)
            combined_info.update(info)
            if terminated or truncated:
                break

        if observation is None:
            raise RuntimeError("RepeatAction.step called before reset.")

        return observation, total_reward, terminated, truncated, combined_info


__all__ = ["RepeatAction"]
