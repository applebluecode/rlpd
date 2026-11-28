"""Memory-efficient replay buffer for frame-stacked pixel observations."""

from __future__ import annotations

import copy
from typing import Iterable, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

from rlpd.data.dataset import DatasetDict, _sample
from rlpd.data.replay_buffer import ReplayBuffer


def _remove_batch_dim(value):
    if isinstance(value, dict):
        return {key: _remove_batch_dim(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_remove_batch_dim(item) for item in value)
    return value[0]


class MemoryEfficientReplayBuffer(ReplayBuffer):
    """Store individual frames and reconstruct frame stacks when sampling.

    Observations for the pixel keys are stored without their stacking
    dimension.  At sample time a sliding window of ``num_stack + 1`` frames is
    used to build both ``observations`` and ``next_observations``.
    """

    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
        pixel_keys: Tuple[str, ...] = ("pixels",),
        num_stack: Optional[int] = None,
    ) -> None:
        self.pixel_keys = tuple(pixel_keys)

        observation_space = copy.deepcopy(observation_space)
        self._num_stack: Optional[int] = num_stack
        self._pixel_channels = {}
        for pixel_key in self.pixel_keys:
            pixel_obs_space = observation_space.spaces[pixel_key]
            if self._num_stack is None:
                # Assume the last dimension is the frame stack (the reference
                # behaviour, appropriate for single-channel pixels).
                self._num_stack = pixel_obs_space.shape[-1]
            channels = pixel_obs_space.shape[-1] // self._num_stack
            if channels * self._num_stack != pixel_obs_space.shape[-1]:
                raise ValueError(
                    f"Pixel dimension {pixel_obs_space.shape[-1]} is not "
                    f"divisible by num_stack={self._num_stack}."
                )
            self._pixel_channels[pixel_key] = channels
            low = pixel_obs_space.low[..., :channels]
            high = pixel_obs_space.high[..., :channels]
            unstacked_pixel_obs_space = Box(
                low=low, high=high, dtype=pixel_obs_space.dtype
            )
            observation_space.spaces[pixel_key] = unstacked_pixel_obs_space

        next_observation_space_dict = copy.deepcopy(observation_space.spaces)
        for pixel_key in self.pixel_keys:
            next_observation_space_dict.pop(pixel_key)
        next_observation_space = gym.spaces.Dict(next_observation_space_dict)

        self._first = True
        self._is_correct_index = np.full(capacity, False, dtype=bool)

        super().__init__(
            observation_space,
            action_space,
            capacity,
            next_observation_space=next_observation_space,
        )

    def insert(self, data_dict: DatasetDict) -> None:
        if (
            self._insert_index == 0
            and self._capacity == len(self)
            and not self._first
        ):
            indxs = np.arange(len(self) - self._num_stack, len(self))
            for indx in indxs:
                element = super().sample(1, indx=np.asarray([indx]))
                element = _remove_batch_dim(element)
                self._is_correct_index[self._insert_index] = False
                super().insert(element)

        data_dict = data_dict.copy()
        data_dict["observations"] = data_dict["observations"].copy()
        data_dict["next_observations"] = data_dict["next_observations"].copy()

        obs_pixels = {}
        next_obs_pixels = {}
        for pixel_key in self.pixel_keys:
            obs_pixels[pixel_key] = data_dict["observations"].pop(pixel_key)
            next_obs_pixels[pixel_key] = data_dict["next_observations"].pop(pixel_key)

        if self._first:
            for i in range(self._num_stack):
                for pixel_key in self.pixel_keys:
                    channels = self._pixel_channels[pixel_key]
                    frames = obs_pixels[pixel_key].reshape(
                        *obs_pixels[pixel_key].shape[:-1],
                        self._num_stack,
                        channels,
                    )
                    data_dict["observations"][pixel_key] = frames[..., i, :]

                self._is_correct_index[self._insert_index] = False
                super().insert(data_dict)

        for pixel_key in self.pixel_keys:
            channels = self._pixel_channels[pixel_key]
            data_dict["observations"][pixel_key] = next_obs_pixels[pixel_key][
                ..., -channels:
            ]

        self._first = bool(data_dict["dones"])

        self._is_correct_index[self._insert_index] = True
        super().insert(data_dict)

        for i in range(self._num_stack):
            indx = (self._insert_index + i) % len(self)
            self._is_correct_index[indx] = False

    def sample(
        self,
        batch_size: int,
        keys: Optional[Iterable[str]] = None,
        indx: Optional[np.ndarray] = None,
        pack_obs_and_next_obs: bool = False,
    ) -> DatasetDict:
        if indx is None:
            indx = self.np_random.integers(len(self), size=batch_size)
            valid_indices = np.flatnonzero(self._is_correct_index[: len(self)])
            if valid_indices.size == 0:
                # The buffer is still in its warm-up phase; sampling is safe
                # but frame stacks may be incomplete.
                pass
            else:
                for i in range(batch_size):
                    for _ in range(100):
                        if self._is_correct_index[indx[i]]:
                            break
                        indx[i] = int(self.np_random.choice(valid_indices))
        else:
            indx = np.asarray(indx)

        if keys is None:
            keys = list(self.dataset_dict.keys())
        else:
            keys = list(keys)
        assert "observations" in keys, "observations must be sampled."
        keys.remove("observations")

        batch = super().sample(batch_size, keys=keys, indx=indx)

        obs_keys = list(self.dataset_dict["observations"].keys())
        for pixel_key in self.pixel_keys:
            obs_keys.remove(pixel_key)

        batch["observations"] = {}
        for key in obs_keys:
            batch["observations"][key] = _sample(
                self.dataset_dict["observations"][key], indx
            )

        for pixel_key in self.pixel_keys:
            channels = self._pixel_channels[pixel_key]
            obs_pixels = self.dataset_dict["observations"][pixel_key]
            obs_pixels = np.lib.stride_tricks.sliding_window_view(
                obs_pixels, self._num_stack + 1, axis=0
            )
            # (window, H, W, C, stack) -> (window, H, W, stack, C)
            obs_pixels = np.moveaxis(obs_pixels, -1, -2)
            obs_pixels = obs_pixels.reshape(
                *obs_pixels.shape[:-2],
                (self._num_stack + 1) * channels,
            )
            obs_pixels = obs_pixels[indx - self._num_stack]

            if pack_obs_and_next_obs:
                batch["observations"][pixel_key] = obs_pixels
            else:
                batch["observations"][pixel_key] = obs_pixels[
                    ..., : channels * self._num_stack
                ]
                if "next_observations" in keys and isinstance(
                    batch.get("next_observations"), dict
                ):
                    batch["next_observations"][pixel_key] = obs_pixels[
                        ..., channels:
                    ]

        return batch


__all__ = ["MemoryEfficientReplayBuffer"]
