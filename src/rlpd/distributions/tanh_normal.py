"""A PyTorch port of rlpd.distributions.tanh_normal."""

from typing import Any, Callable, Optional

import torch
from torch import Tensor, nn
from torch.distributions import Independent
from torch.distributions import Normal as TorchNormal
from torch.nn.parameter import UninitializedParameter

from rlpd.distributions.tanh_transformed import TanhTransformedDistribution


def _init_output_layer(layer: nn.Linear) -> None:
    if isinstance(layer.weight, UninitializedParameter):
        return
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)


class Normal(nn.Module):
    """Gaussian policy network.

    The network predicts the location and (optionally state-dependent) scale
    of a diagonal Gaussian.  With ``squash_tanh=True`` the returned
    distribution is the tanh-transformed distribution used by SAC.
    """

    def __init__(
        self,
        base_cls: Callable[[], nn.Module],
        action_dim: int,
        log_std_min: Optional[float] = -20.0,
        log_std_max: Optional[float] = 2.0,
        state_dependent_std: bool = True,
        squash_tanh: bool = False,
    ) -> None:
        super().__init__()
        self.base = base_cls()
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.state_dependent_std = state_dependent_std
        self.squash_tanh = squash_tanh

        output_dim = getattr(self.base, "output_dim", None)
        self.mean_layer = (
            nn.Linear(output_dim, action_dim)
            if output_dim is not None
            else nn.LazyLinear(action_dim)
        )
        _init_output_layer(self.mean_layer)

        if state_dependent_std:
            self.log_std_layer = (
                nn.Linear(output_dim, action_dim)
                if output_dim is not None
                else nn.LazyLinear(action_dim)
            )
            _init_output_layer(self.log_std_layer)
            self.log_std = None
        else:
            self.log_std_layer = None
            self.log_std = nn.Parameter(torch.zeros(action_dim))

    @property
    def output_dim(self) -> int:
        return self.action_dim

    def forward(self, inputs: Tensor, *args: Any, **kwargs: Any):
        x = self.base(inputs, *args, **kwargs)

        means = self.mean_layer(x)
        if self.state_dependent_std:
            log_stds = self.log_std_layer(x)
        else:
            log_stds = self.log_std.expand_as(means)

        log_stds = torch.clamp(log_stds, self.log_std_min, self.log_std_max)
        distribution = Independent(
            TorchNormal(loc=means, scale=torch.exp(log_stds)), 1
        )

        if self.squash_tanh:
            return TanhTransformedDistribution(distribution)
        return distribution


class TanhNormal(Normal):
    """Convenience subclass with ``squash_tanh=True``."""

    def __init__(
        self, base_cls: Callable[[], nn.Module], action_dim: int, **kwargs: Any
    ) -> None:
        kwargs.pop("squash_tanh", None)
        super().__init__(
            base_cls=base_cls,
            action_dim=action_dim,
            squash_tanh=True,
            **kwargs,
        )


__all__ = ["Normal", "TanhNormal"]
