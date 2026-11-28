"""Seeding helper for gymnasium environments."""

from __future__ import annotations

import gymnasium as gym


class UniversalSeed(gym.Wrapper):
    """Seed the environment and both spaces whenever ``reset(seed=...)`` is used."""

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.action_space.seed(seed)
            self.observation_space.seed(seed)
            unwrapped = self.env.unwrapped
            unwrapped.action_space.seed(seed)
            unwrapped.observation_space.seed(seed)
        return self.env.reset(seed=seed, options=options)

    def seed(self, seed: int):
        """Compatibility helper for callers using the old gym API."""
        self.action_space.seed(seed)
        self.observation_space.seed(seed)
        self.env.unwrapped.action_space.seed(seed)
        self.env.unwrapped.observation_space.seed(seed)
        return [seed]


__all__ = ["UniversalSeed"]
