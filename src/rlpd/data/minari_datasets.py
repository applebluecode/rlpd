"""Minari-backed offline dataset adapter.

D4RL offline data has moved to Minari.  This adapter converts Minari episodes
into the flat dictionary-of-arrays format used by the SAC/DrQ learners:
``observations``, ``next_observations``, ``actions``, ``rewards``, ``masks``
and ``dones``.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

import gymnasium as gym
import numpy as np

from rlpd.data.dataset import Dataset


def _tree_length(value: Any) -> int:
    if isinstance(value, dict):
        return _tree_length(next(iter(value.values())))
    if isinstance(value, tuple):
        return _tree_length(value[0])
    return len(value)


def _slice_tree(value: Any, start: int, stop: int) -> Any:
    if isinstance(value, dict):
        return {key: _slice_tree(item, start, stop) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_slice_tree(item, start, stop) for item in value)
    return value[start:stop]


def _concat_tree(values: Iterable[Any]) -> Any:
    values = list(values)
    if not values:
        raise ValueError("Cannot concatenate an empty sequence.")
    first = values[0]
    if isinstance(first, dict):
        return {
            key: _concat_tree([value[key] for value in values])
            for key in first
        }
    if isinstance(first, tuple):
        return tuple(
            _concat_tree([value[i] for value in values])
            for i in range(len(first))
        )
    return np.concatenate(values, axis=0)


def _flatten_observation(space: gym.Space, observation: Any) -> np.ndarray:
    """Flatten a batched observation according to a target gymnasium space."""
    if isinstance(space, gym.spaces.Dict):
        pieces = [
            _flatten_observation(subspace, observation[key])
            for key, subspace in space.spaces.items()
        ]
        return np.concatenate(pieces, axis=-1)
    if isinstance(space, gym.spaces.Tuple):
        pieces = [
            _flatten_observation(subspace, observation[i])
            for i, subspace in enumerate(space.spaces)
        ]
        return np.concatenate(pieces, axis=-1)
    if isinstance(space, gym.spaces.Box):
        return np.asarray(observation)
    if isinstance(
        space,
        (
            gym.spaces.Discrete,
            gym.spaces.MultiDiscrete,
            gym.spaces.MultiBinary,
        ),
    ):
        return np.asarray(observation).reshape(*np.shape(observation), 1)
    raise TypeError(f"Unsupported observation space for flattening: {type(space)}")


class MinariDataset(Dataset):
    """Load a Minari dataset and expose the RLPD ``Dataset`` interface.

    Args:
        dataset_id: Minari dataset id, e.g. ``mujoco/halfcheetah/expert-v0``
            or ``D4RL/antmaze/umaze-v2``.
        download: Whether Minari should download a remote dataset to its local
            cache (default ``~/.minari``, configurable through
            ``MINARI_DATASETS_PATH``).
        observation_space: Optional target observation space.  When the
            training environment flattens a Dict observation space, pass
            ``env.observation_space`` here so dataset observations are
            flattened in the same order.
        episode_indices: Optional subset of episodes to load.
    """

    def __init__(
        self,
        dataset_id: str,
        download: bool = True,
        observation_space: Optional[gym.Space] = None,
        episode_indices: Optional[Iterable[int]] = None,
        minari_dataset: Any = None,
        **load_kwargs: Any,
    ) -> None:
        if minari_dataset is None:
            try:
                import minari
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise ImportError(
                    "MinariDataset requires the `minari` package. "
                    "Install it with `uv add 'minari[hf,hdf5]'`."
                ) from exc
            minari_dataset = minari.load_dataset(
                dataset_id, download=download
            )

        self.dataset_id = dataset_id
        self.minari_dataset = minari_dataset
        self.source_observation_space = minari_dataset.observation_space
        self.action_space = minari_dataset.action_space
        if episode_indices is None:
            episodes = list(self.minari_dataset.iterate_episodes())
        else:
            episodes = list(
                self.minari_dataset.iterate_episodes(episode_indices)
            )

        source_space = self.minari_dataset.observation_space
        target_space = observation_space
        flatten = (
            target_space is not None
            and target_space != source_space
            and isinstance(target_space, gym.spaces.Box)
        )

        episode_batches = []
        for episode in episodes:
            num_steps = len(episode.rewards)
            observations = episode.observations
            obs_len = _tree_length(observations)

            if obs_len == num_steps + 1:
                obs = _slice_tree(observations, 0, num_steps)
                next_obs = _slice_tree(observations, 1, num_steps + 1)
            elif obs_len == num_steps:
                obs = observations
                next_obs = observations
            else:
                raise ValueError(
                    f"Unexpected Minari observation length {obs_len} for "
                    f"episode with {num_steps} transitions."
                )

            if flatten:
                obs = _flatten_observation(source_space, obs)
                next_obs = _flatten_observation(source_space, next_obs)

            terminations = np.asarray(episode.terminations, dtype=bool)
            truncations = np.asarray(episode.truncations, dtype=bool)
            dones = terminations | truncations

            episode_batches.append(
                {
                    "observations": obs,
                    "next_observations": next_obs,
                    "actions": np.asarray(episode.actions),
                    "rewards": np.asarray(episode.rewards, dtype=np.float32),
                    "masks": (1.0 - terminations.astype(np.float32)),
                    "dones": dones,
                }
            )

        if not episode_batches:
            raise ValueError(f"Minari dataset {dataset_id!r} has no episodes.")
        dataset_dict = {
            key: _concat_tree([batch[key] for batch in episode_batches])
            for key in episode_batches[0]
        }

        # Minari may return float64 observations; keep floating-point data in
        # float32 for torch, while preserving uint8 image observations.
        for key in ("observations", "next_observations"):
            if isinstance(dataset_dict[key], np.ndarray):
                array = dataset_dict[key]
                if np.issubdtype(array.dtype, np.floating):
                    dataset_dict[key] = array.astype(np.float32)
            elif isinstance(dataset_dict[key], dict):
                dataset_dict[key] = _cast_floating_leaves(
                    dataset_dict[key], np.float32
                )

        if isinstance(dataset_dict["actions"], np.ndarray):
            actions = dataset_dict["actions"]
            if np.issubdtype(actions.dtype, np.floating):
                dataset_dict["actions"] = actions.astype(np.float32)

        if (
            isinstance(target_space, gym.spaces.Box)
            and isinstance(dataset_dict["observations"], np.ndarray)
            and dataset_dict["observations"].shape[1:] != target_space.shape
        ):
            raise ValueError(
                "Minari observation shape "
                f"{dataset_dict['observations'].shape[1:]} does not match the "
                f"environment observation space {target_space.shape}. "
                "Use --use_dataset_env or pass a matching dataset/environment."
            )

        super().__init__(dataset_dict)


def _cast_floating_leaves(value: Any, dtype) -> Any:
    if isinstance(value, dict):
        return {key: _cast_floating_leaves(item, dtype) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cast_floating_leaves(item, dtype) for item in value)
    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating):
        return value.astype(dtype)
    return value


__all__ = ["MinariDataset"]
