"""Evaluation utilities for gymnasium environments."""

from __future__ import annotations

from typing import Dict

import gymnasium as gym
import numpy as np

from rlpd.utils import record_episode_statistics
from rlpd.wrappers.wandb_video import WANDBVideo


def evaluate(
    agent,
    env: gym.Env,
    num_episodes: int,
    save_video: bool = False,
) -> Dict[str, float]:
    if save_video:
        env = WANDBVideo(env, name="eval_video", max_videos=1)

    env = record_episode_statistics(env, max(1, num_episodes))

    for _ in range(num_episodes):
        observation, info = env.reset()
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = agent.eval_actions(observation)
            observation, _, terminated, truncated, info = env.step(action)

    return {
        "return": float(np.mean(env.return_queue)),
        "length": float(np.mean(env.length_queue)),
    }


__all__ = ["evaluate"]
