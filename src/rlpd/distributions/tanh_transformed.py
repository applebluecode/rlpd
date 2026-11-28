"""A PyTorch port of rlpd.distributions.tanh_transformed."""

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Distribution, constraints


class TanhTransformedDistribution(Distribution):
    """``Tanh`` bijector applied to a base distribution.

    The log-density includes the change-of-variables correction, and the
    event dimensions of the base distribution are preserved.  ``rsample`` is
    reparameterized so it can be used to train the actor.
    """

    arg_constraints = {}
    has_rsample = True

    def __init__(
        self,
        distribution: Distribution,
        validate_args: Optional[bool] = None,
    ) -> None:
        self.distribution = distribution
        super().__init__(
            batch_shape=distribution.batch_shape,
            event_shape=distribution.event_shape,
            validate_args=validate_args,
        )

    @property
    def mean(self) -> Tensor:
        return torch.tanh(self.distribution.mean)

    @property
    def mode(self) -> Tensor:
        return torch.tanh(self.distribution.mode)

    @property
    def support(self) -> constraints.Constraint:
        return constraints.interval(
            torch.full_like(self.distribution.mean, -1.0),
            torch.full_like(self.distribution.mean, 1.0),
        )

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        return torch.tanh(self.distribution.rsample(sample_shape))

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        return torch.tanh(self.distribution.sample(sample_shape))

    def log_prob(self, value: Tensor) -> Tensor:
        # atanh is undefined at exactly +/-1, which can happen numerically.
        eps = torch.finfo(value.dtype).eps
        value = value.clamp(min=-1.0 + eps, max=1.0 - eps)
        x = torch.atanh(value)

        log_prob = self.distribution.log_prob(x)
        correction = 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))

        event_dim = len(self.event_shape)
        if event_dim > 0:
            correction = correction.sum(dim=tuple(range(-event_dim, 0)))
        return log_prob - correction

    def entropy(self) -> Tensor:
        raise NotImplementedError(
            "The entropy of a tanh-transformed distribution has no closed form."
        )


__all__ = ["TanhTransformedDistribution"]
