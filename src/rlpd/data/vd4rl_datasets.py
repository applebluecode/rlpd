"""V-D4RL pixel dataset loader."""

from __future__ import annotations

import os
import pathlib
import random
from collections import deque
from typing import Optional

import gymnasium as gym
import numpy as np

from rlpd.data.memory_efficient_replay_buffer import MemoryEfficientReplayBuffer

VD4RL_DIR = "~/.vd4rl"


def get_dataset_dir(
    env: gym.Env, dataset_level: str, dataset_path: Optional[str] = None
) -> pathlib.Path:
    spec = getattr(env.unwrapped, "spec", None)
    if spec is not None and getattr(spec, "id", None) is not None:
        env_name = spec.id
    else:
        env_name = env.unwrapped.__class__.__name__
    env_name = "_".join(env_name.split("-")[:-1])

    root = dataset_path if dataset_path else VD4RL_DIR
    dataset_dir = os.path.join(
        root, "main", f"{env_name}/{dataset_level}/64px"
    )
    return pathlib.Path(os.path.expanduser(dataset_dir))


def load_episodes(
    directory: pathlib.Path,
    capacity: Optional[int] = None,
    keep_temporal_order: bool = False,
) -> dict:
    filenames = sorted(directory.glob("*.npz"))
    if not keep_temporal_order:
        print("Shuffling order of offline trajectories!")
        random.Random(0).shuffle(filenames)

    if capacity:
        num_steps = 0
        num_episodes = 0
        for filename in reversed(filenames):
            length = int(str(filename).split("-")[-1][:-4])
            num_steps += length
            num_episodes += 1
            if num_steps >= capacity:
                break
        filenames = filenames[-num_episodes:]

    episodes = {}
    for filename in filenames:
        try:
            with filename.open("rb") as file:
                episode = dict(np.load(file))
                if "is_terminal" not in episode:
                    episode["is_terminal"] = episode["discount"] == 0.0
        except Exception as exc:  # pragma: no cover - depends on data files
            print(f"Could not load episode {filename}: {exc}")
            continue
        episodes[str(filename)] = episode
    return episodes


def convert(value):
    value = np.asarray(value)
    if np.issubdtype(value.dtype, np.floating):
        return value.astype(np.float32)
    if np.issubdtype(value.dtype, np.signedinteger):
        return value.astype(np.int32)
    if np.issubdtype(value.dtype, np.uint8):
        return value.astype(np.uint8)
    return value


class VD4RLDataset(MemoryEfficientReplayBuffer):
    """Load V-D4RL episodes into a memory-efficient replay buffer."""

    def __init__(
        self,
        env: gym.Env,
        dataset_level: str,
        pixel_keys: tuple = ("pixels",),
        capacity: int = 500_000,
        dataset_path: Optional[str] = None,
        num_stack: Optional[int] = None,
    ) -> None:
        super().__init__(
            env.observation_space,
            env.action_space,
            capacity=capacity,
            pixel_keys=pixel_keys,
            num_stack=num_stack,
        )

        dataset_dir = get_dataset_dir(env, dataset_level, dataset_path)
        episode_dict = load_episodes(dataset_dir, keep_temporal_order=True)
        pixel_space = env.observation_space.spaces[pixel_keys[0]]
        framestack = num_stack if num_stack is not None else pixel_space.shape[-1]

        for episode in episode_dict.values():
            images = convert(episode["image"])
            actions = convert(episode["action"])
            rewards = convert(episode["reward"])
            terminals = convert(episode["is_terminal"]).astype(bool)
            is_first = convert(episode.get("is_first", np.arange(len(images)) == 0)).astype(bool)

            stacked_frames: deque = deque(maxlen=framestack)
            next_stacked_frames: deque = deque(maxlen=framestack)

            for i in range(len(images)):
                if is_first[i] or len(stacked_frames) == 0:
                    stacked_frames.clear()
                    next_stacked_frames.clear()
                    while len(stacked_frames) < framestack:
                        stacked_frames.append(images[i])
                        next_stacked_frames.append(images[i])
                    continue

                next_stacked_frames.append(images[i])

                # ``stacked_frames`` ends at image i-1 and
                # ``next_stacked_frames`` ends at image i, so this is the
                # transition (i-1 -> i).
                transition = i - 1
                data_dict = {
                    "observations": {
                        pixel_keys[0]: np.concatenate(
                            list(stacked_frames), axis=-1
                        )
                    },
                    "actions": actions[transition],
                    "rewards": np.float32(rewards[transition]),
                    "masks": np.float32(1.0 - terminals[transition]),
                    "dones": np.bool_(terminals[transition]),
                    "next_observations": {
                        pixel_keys[0]: np.concatenate(
                            list(next_stacked_frames), axis=-1
                        )
                    },
                }
                self.insert(data_dict)

                stacked_frames.append(images[i])


__all__ = ["VD4RLDataset", "VD4RL_DIR", "get_dataset_dir", "load_episodes"]
