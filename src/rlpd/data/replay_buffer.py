"""Replay buffers compatible with gymnasium observation/action spaces."""

from __future__ import annotations

import collections
from typing import Any, Optional, Union

import gymnasium as gym
import numpy as np

from rlpd.data.dataset import Dataset, DatasetDict


def _empty_for_space(space: gym.Space, capacity: int) -> np.ndarray:
    """Allocate a pre-allocated numpy array for a gymnasium space."""
    if isinstance(space, gym.spaces.Box):
        return np.empty((capacity, *space.shape), dtype=space.dtype)
    if isinstance(space, gym.spaces.Dict):
        raise TypeError("Use _init_replay_dict for Dict spaces.")
    if isinstance(space, gym.spaces.Tuple):
        raise TypeError("Use _init_replay_dict for Tuple spaces.")
    if isinstance(
        space,
        (
            gym.spaces.Discrete,
            gym.spaces.MultiDiscrete,
            gym.spaces.MultiBinary,
        ),
    ):
        return np.empty((capacity, *space.shape), dtype=space.dtype)
    raise TypeError(f"Unsupported space type: {type(space)}.")


def _init_replay_dict(space: gym.Space, capacity: int) -> Union[np.ndarray, DatasetDict]:
    if isinstance(space, gym.spaces.Dict):
        return {
            key: _init_replay_dict(subspace, capacity)
            for key, subspace in space.spaces.items()
        }
    if isinstance(space, gym.spaces.Tuple):
        return tuple(_init_replay_dict(subspace, capacity) for subspace in space.spaces)
    return _empty_for_space(space, capacity)


def _insert_recursively(
    dataset_dict: Union[np.ndarray, dict, tuple],
    data_dict: Any,
    insert_index: int,
) -> None:
    if isinstance(dataset_dict, np.ndarray):
        dataset_dict[insert_index] = data_dict
    elif isinstance(dataset_dict, dict):
        assert dataset_dict.keys() == data_dict.keys()
        for key in dataset_dict:
            _insert_recursively(dataset_dict[key], data_dict[key], insert_index)
    elif isinstance(dataset_dict, tuple):
        for target, value in zip(dataset_dict, data_dict):
            _insert_recursively(target, value, insert_index)
    else:
        raise TypeError(f"Unsupported type: {type(dataset_dict)}.")


def _to_torch_tree(value: Any, device: Any) -> Any:
    import torch

    if isinstance(value, dict):
        return {key: _to_torch_tree(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_torch_tree(item, device) for item in value)
    return torch.as_tensor(value, device=device)


class ReplayBuffer(Dataset):
    """A fixed-capacity circular replay buffer.

    The buffer is initialized from gymnasium spaces, so it supports both flat
    ``Box`` observations and nested ``Dict`` observations (e.g. pixels plus
    proprioceptive state).
    """

    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
        next_observation_space: Optional[gym.Space] = None,
    ) -> None:
        if next_observation_space is None:
            next_observation_space = observation_space

        observation_data = _init_replay_dict(observation_space, capacity)
        next_observation_data = _init_replay_dict(next_observation_space, capacity)
        dataset_dict = dict(
            observations=observation_data,
            next_observations=next_observation_data,
            actions=_init_replay_dict(action_space, capacity),
            rewards=np.empty((capacity,), dtype=np.float32),
            masks=np.empty((capacity,), dtype=np.float32),
            dones=np.empty((capacity,), dtype=bool),
        )

        super().__init__(dataset_dict)

        self._size = 0
        self._capacity = capacity
        self._insert_index = 0

    def __len__(self) -> int:
        return self._size

    @property
    def capacity(self) -> int:
        return self._capacity

    def insert(self, data_dict: DatasetDict) -> None:
        _insert_recursively(self.dataset_dict, data_dict, self._insert_index)

        self._insert_index = (self._insert_index + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def get_iterator(
        self,
        queue_size: int = 2,
        sample_args: Optional[dict] = None,
        device: Any = None,
    ):
        """Yield prefetched batches, optionally moved to a torch device."""
        sample_args = sample_args or {}
        queue: collections.deque = collections.deque()

        def enqueue(n: int) -> None:
            for _ in range(n):
                data = self.sample(**sample_args)
                if device is not None:
                    data = _to_torch_tree(data, device)
                queue.append(data)

        enqueue(queue_size)
        while queue:
            yield queue.popleft()
            enqueue(1)


__all__ = ["ReplayBuffer", "_init_replay_dict", "_insert_recursively"]
