"""A PyTorch port of rlpd.networks.state_action_value."""

from typing import Any, Callable, Optional

import torch
from torch import Tensor, nn

from rlpd.networks.mlp import default_init


class StateActionValue(nn.Module):
    """Concatenate observations and actions, then map them to a scalar Q value."""

    def __init__(self, base_cls: Callable[[], nn.Module]) -> None:
        super().__init__()
        self.base = base_cls()
        output_dim: Optional[int] = getattr(self.base, "output_dim", None)
        if output_dim is None:
            self.value_layer = nn.LazyLinear(1)
        else:
            self.value_layer = nn.Linear(output_dim, 1)
            default_init()(self.value_layer.weight)
            nn.init.zeros_(self.value_layer.bias)

    @property
    def output_dim(self) -> int:
        return 1

    def forward(
        self, observations: Tensor, actions: Tensor, *args: Any, **kwargs: Any
    ) -> Tensor:
        inputs = torch.cat([observations, actions], dim=-1)
        outputs = self.base(inputs, *args, **kwargs)
        value = self.value_layer(outputs)
        return value.squeeze(-1)


__all__ = ["StateActionValue"]
