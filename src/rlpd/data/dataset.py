"""Minimal dataset utilities needed by the SAC learner.

The JAX implementation returns ``flax.core.frozen_dict.FrozenDict`` objects and
also exposes JAX-specific sampling helpers.  This port keeps the plain
dictionary interface and samples NumPy batches; the learner converts batches
to tensors internally.
"""

from typing import Dict, Iterable, Optional, Tuple, Union

import numpy as np

from rlpd.types import DatasetDict, DataType

__all__ = ["Dataset", "DatasetDict", "_check_lengths", "_sample", "_subselect"]


def _check_lengths(dataset_dict: DatasetDict, dataset_len: Optional[int] = None) -> int:
    for value in dataset_dict.values():
        if isinstance(value, dict):
            dataset_len = _check_lengths(value, dataset_len)
        elif isinstance(value, np.ndarray):
            item_len = len(value)
            dataset_len = dataset_len or item_len
            assert dataset_len == item_len, "Inconsistent item lengths in the dataset."
        else:
            raise TypeError(f"Unsupported type: {type(value)}.")
    if dataset_len is None:
        raise ValueError("Cannot determine the length of an empty dataset.")
    return dataset_len


def _subselect(dataset_dict: DatasetDict, index: np.ndarray) -> DatasetDict:
    new_dataset_dict: DatasetDict = {}
    for key, value in dataset_dict.items():
        if isinstance(value, dict):
            new_dataset_dict[key] = _subselect(value, index)
        elif isinstance(value, np.ndarray):
            new_dataset_dict[key] = value[index]
        else:
            raise TypeError(f"Unsupported type: {type(value)}.")
    return new_dataset_dict


def _sample(
    dataset_dict: Union[np.ndarray, DatasetDict], indx: np.ndarray
) -> DataType:
    if isinstance(dataset_dict, np.ndarray):
        return dataset_dict[indx]
    if isinstance(dataset_dict, dict):
        return {key: _sample(value, indx) for key, value in dataset_dict.items()}
    raise TypeError(f"Unsupported type: {type(dataset_dict)}.")


class Dataset:
    """A small dict-backed dataset with random mini-batch sampling."""

    def __init__(self, dataset_dict: DatasetDict, seed: Optional[int] = None) -> None:
        self.dataset_dict = dataset_dict
        self.dataset_len = _check_lengths(dataset_dict)
        self._rng = np.random.default_rng(seed)
        self._seed = seed

    def seed(self, seed: Optional[int] = None) -> list:
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        return [seed]

    @property
    def np_random(self) -> np.random.Generator:
        return self._rng

    def __len__(self) -> int:
        return self.dataset_len

    def sample(
        self,
        batch_size: int,
        keys: Optional[Iterable[str]] = None,
        indx: Optional[np.ndarray] = None,
    ) -> Dict[str, DataType]:
        if indx is None:
            indx = self._rng.integers(len(self), size=batch_size)

        if keys is None:
            keys = self.dataset_dict.keys()

        return {
            key: _sample(self.dataset_dict[key], indx)
            for key in keys
        }

    def split(self, ratio: float) -> Tuple["Dataset", "Dataset"]:
        if not 0 < ratio < 1:
            raise ValueError(f"ratio must be in (0, 1), got {ratio}.")

        index = np.arange(len(self), dtype=np.int64)
        self._rng.shuffle(index)
        split = int(self.dataset_len * ratio)
        return (
            Dataset(_subselect(self.dataset_dict, index[:split])),
            Dataset(_subselect(self.dataset_dict, index[split:])),
        )
