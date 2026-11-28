"""A PyTorch port of rlpd.networks.ensemble."""

from typing import Any, Callable, List, Optional, Tuple

import torch
from torch import Tensor, nn


class Ensemble(nn.Module):
    """A heterogeneous-free ensemble implemented as a ``ModuleList``.

    Unlike the Flax implementation (which uses ``nn.vmap``), every member is
    an independent module.  The forward pass stacks the members along a new
    leading dimension, matching the reference output shape ``(num, batch)``.
    """

    def __init__(self, net_cls: Callable[[], nn.Module], num: int = 2) -> None:
        super().__init__()
        if num <= 0:
            raise ValueError(f"num must be positive, got {num}.")
        self.num = num
        self.networks = nn.ModuleList([net_cls() for _ in range(num)])

    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        return torch.stack([net(*args, **kwargs) for net in self.networks], dim=0)

    def __len__(self) -> int:
        return len(self.networks)


def subsample_ensemble(
    ensemble: Ensemble,
    num_sample: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[List[int], List[nn.Module]]:
    """Sample ``num_sample`` members from an ``Ensemble`` without replacement.

    This is the PyTorch analogue of ``rlpd.networks.subsample_ensemble`` and is
    used for REDQ-style target-network subsampling.

    Returns the selected indices together with the corresponding modules.
    """
    num_qs = len(ensemble)
    if num_sample is None or num_sample >= num_qs:
        indices = list(range(num_qs))
    else:
        indices = (
            torch.randperm(num_qs, generator=generator)[:num_sample].tolist()
        )
    return indices, [ensemble.networks[i] for i in indices]


__all__ = ["Ensemble", "subsample_ensemble"]
