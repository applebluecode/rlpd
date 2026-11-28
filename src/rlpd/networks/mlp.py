"""A PyTorch port of rlpd.networks.mlp."""

from typing import Callable, Optional, Sequence

import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parameter import UninitializedParameter


def default_init(scale: float = 1.0) -> Callable[[Tensor], Tensor]:
    """Return the Xavier-uniform initializer used by the JAX implementation.

    In Flax, ``nn.initializers.xavier_uniform(scale)`` scales the uniform
    bounds by ``scale``; PyTorch exposes the same behaviour through ``gain``.
    """

    def init_(tensor: Tensor) -> Tensor:
        return nn.init.xavier_uniform_(tensor, gain=scale)

    return init_


def _init_linear(layer: nn.Module, scale: float = 1.0) -> None:
    """Initialize a ``nn.Linear`` (or lazy variant) like Flax's ``Dense``."""
    if isinstance(layer.weight, UninitializedParameter):
        # The next forward pass will materialize the parameters.  Lazy layers
        # are only used when the input dimension is not supplied explicitly.
        return
    nn.init.xavier_uniform_(layer.weight, gain=scale)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class MLP(nn.Module):
    """Multi-layer perceptron with the same layer ordering as the reference.

    For every hidden layer the forward pass is::

        Linear -> Dropout -> LayerNorm -> activation

    Dropout, LayerNorm and the activation are only applied to the last layer
    when ``activate_final`` is true.
    """

    def __init__(
        self,
        hidden_dims: Sequence[int],
        input_dim: Optional[int] = None,
        activations: Callable[[Tensor], Tensor] = F.relu,
        activate_final: bool = False,
        use_layer_norm: bool = False,
        scale_final: Optional[float] = None,
        dropout_rate: Optional[float] = None,
        use_pnorm: bool = False,
    ) -> None:
        super().__init__()

        self.hidden_dims = tuple(hidden_dims)
        self.input_dim = input_dim
        self.activate_final = activate_final
        self.use_layer_norm = use_layer_norm
        self.dropout_rate = dropout_rate
        self.use_pnorm = use_pnorm
        self.activations = activations

        if not self.hidden_dims:
            if input_dim is None:
                raise ValueError(
                    "input_dim is required when hidden_dims is empty."
                )
            self.output_dim = input_dim
            self.layers = nn.ModuleList()
            self.layer_norms = nn.ModuleList()
            return

        layers = []
        in_dim = input_dim
        for i, size in enumerate(self.hidden_dims):
            is_final = i + 1 == len(self.hidden_dims)
            if in_dim is None:
                layer = nn.LazyLinear(size)
            else:
                layer = nn.Linear(in_dim, size)
            _init_linear(
                layer, scale=scale_final if is_final and scale_final is not None else 1.0
            )
            layers.append(layer)
            in_dim = size

        self.layers = nn.ModuleList(layers)
        self.output_dim = self.hidden_dims[-1]
        if use_layer_norm:
            self.layer_norms = nn.ModuleList(
                nn.LayerNorm(size) for size in self.hidden_dims
            )
        else:
            self.layer_norms = nn.ModuleList()

    def forward(self, x: Tensor, training: bool = False) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i + 1 < len(self.layers) or self.activate_final:
                if self.dropout_rate is not None and self.dropout_rate > 0:
                    x = F.dropout(x, p=self.dropout_rate, training=training)
                if self.use_layer_norm:
                    x = self.layer_norms[i](x)
                x = self.activations(x)

        if self.use_pnorm:
            x = x / x.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-10)
        return x


__all__ = ["MLP", "default_init"]
