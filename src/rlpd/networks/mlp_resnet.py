"""A PyTorch port of the MLPResNetV2 critic network."""

import math
from typing import Callable, Optional

import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parameter import UninitializedParameter


def _flax_dense_init(layer: nn.Linear) -> None:
    """Flax ``Dense``'s default initialization: truncated lecun-normal + zero bias."""
    if isinstance(layer.weight, UninitializedParameter):
        return
    fan_in = layer.weight.shape[1] if layer.weight.dim() > 1 else layer.weight.numel()
    std = 1.0 / math.sqrt(fan_in)
    nn.init.trunc_normal_(layer.weight, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class MLPResNetV2Block(nn.Module):
    """Pre-activation residual MLP block (as in the reference implementation)."""

    def __init__(self, features: int, act: Callable[[Tensor], Tensor] = F.relu):
        super().__init__()
        self.act = act
        self.layer_norm_1 = nn.LayerNorm(features)
        self.linear_1 = nn.Linear(features, features)
        self.layer_norm_2 = nn.LayerNorm(features)
        self.linear_2 = nn.Linear(features, features)
        self.residual_proj: Optional[nn.Linear] = None
        _flax_dense_init(self.linear_1)
        _flax_dense_init(self.linear_2)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        y = self.layer_norm_1(x)
        y = self.act(y)
        y = self.linear_1(y)
        y = self.layer_norm_2(y)
        y = self.act(y)
        y = self.linear_2(y)

        if residual.shape != y.shape:
            if self.residual_proj is None:
                self.residual_proj = nn.Linear(
                    residual.shape[-1], y.shape[-1], device=residual.device
                ).to(residual.dtype)
                _flax_dense_init(self.residual_proj)
            residual = self.residual_proj(residual)

        return residual + y


class MLPResNetV2(nn.Module):
    """MLPResNetV2 with the same layer ordering as the JAX reference."""

    def __init__(
        self,
        num_blocks: int,
        input_dim: Optional[int] = None,
        features: int = 256,
        act: Callable[[Tensor], Tensor] = F.relu,
    ) -> None:
        super().__init__()
        self.features = features
        self.act = act
        self.input_layer = (
            nn.Linear(input_dim, features)
            if input_dim is not None
            else nn.LazyLinear(features)
        )
        _flax_dense_init(self.input_layer)

        self.blocks = nn.ModuleList(
            [MLPResNetV2Block(features, act=act) for _ in range(num_blocks)]
        )
        self.layer_norm = nn.LayerNorm(features)

    @property
    def output_dim(self) -> int:
        return self.features

    def forward(self, x: Tensor, training: bool = False) -> Tensor:
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        x = self.layer_norm(x)
        x = self.act(x)
        return x


__all__ = ["MLPResNetV2", "MLPResNetV2Block"]
