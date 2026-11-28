"""Pixel/state multiplexer (PyTorch port of rlpd.networks.pixel_multiplexer)."""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import torch
from torch import Tensor, nn


class PixelMultiplexer(nn.Module):
    """Encode one or more pixel keys, optionally concatenate state, then run a network.

    ``network_cls`` is a zero-argument callable returning a module.  For the
    actor it should return a distribution-producing module (e.g.
    ``TanhNormal``); for the critic it should return an ensemble whose forward
    signature is ``network(latent, actions, training=...)``.
    """

    def __init__(
        self,
        encoder_cls: Callable[[], nn.Module],
        network_cls: Callable[[], nn.Module],
        latent_dim: int,
        stop_gradient: bool = False,
        pixel_keys: Tuple[str, ...] = ("pixels",),
        depth_keys: Tuple[str, ...] = (),
        state_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.pixel_keys = tuple(pixel_keys)
        self.depth_keys = tuple(depth_keys)
        self.latent_dim = latent_dim
        self.stop_gradient = stop_gradient

        if len(self.depth_keys) == 0:
            self._depth_keys = (None,) * len(self.pixel_keys)
        else:
            if len(self.depth_keys) != len(self.pixel_keys):
                raise ValueError("depth_keys and pixel_keys must have equal length.")
            self._depth_keys = self.depth_keys

        self.encoders = nn.ModuleList([encoder_cls() for _ in self.pixel_keys])
        self.projections = nn.ModuleList(
            [nn.LazyLinear(latent_dim) for _ in self.pixel_keys]
        )
        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(latent_dim) for _ in self.pixel_keys]
        )
        self.network = network_cls()

        if state_dim is not None:
            self.state_projection = nn.Linear(state_dim, latent_dim)
            self.state_layer_norm = nn.LayerNorm(latent_dim)
        else:
            self.state_projection = None
            self.state_layer_norm = None

    @staticmethod
    def _as_tensor(value: Any, device: torch.device) -> Tensor:
        if isinstance(value, Tensor):
            return value.to(device=device, dtype=torch.float32)
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    def _encode_pixels(
        self, observations: dict, key: str, depth_key: Optional[str], index: int
    ) -> Tensor:
        device = next(self.parameters()).device
        x = self._as_tensor(observations[key], device) / 255.0

        if depth_key is not None:
            depth = self._as_tensor(observations[depth_key], device)
            if depth.ndim == x.ndim - 1:
                depth = depth.unsqueeze(-1)
            x = torch.cat([x, depth], dim=-1)

        # HWC -> CHW (keeping the batch dimension).
        if x.ndim == 3:
            x = x.unsqueeze(0)
        x = x.permute(0, 3, 1, 2).contiguous()

        x = self.encoders[index](x)
        if self.stop_gradient:
            x = x.detach()
        x = self.projections[index](x)
        x = self.layer_norms[index](x)
        return torch.tanh(x)

    def forward(
        self,
        observations: dict,
        actions: Optional[Tensor] = None,
        training: bool = False,
    ):
        device = next(self.parameters()).device
        features = [
            self._encode_pixels(observations, key, depth_key, i)
            for i, (key, depth_key) in enumerate(
                zip(self.pixel_keys, self._depth_keys)
            )
        ]
        x = torch.cat(features, dim=-1)

        if "state" in observations:
            state = self._as_tensor(observations["state"], device)
            if state.ndim == 1:
                state = state.unsqueeze(0)
            if self.state_projection is None or self.state_layer_norm is None:
                raise ValueError(
                    "PixelMultiplexer received a 'state' observation but was "
                    "created without state_dim."
                )
            y = self.state_projection(state)
            y = self.state_layer_norm(y)
            y = torch.tanh(y)
            x = torch.cat([x, y], dim=-1)

        if actions is None:
            return self.network(x, training=training)
        actions = self._as_tensor(actions, device)
        return self.network(x, actions, training=training)

    def encoder_parameters(self):
        """Parameters of the convolutional encoders (used for DrQ sharing)."""
        return list(self.encoders.parameters())


__all__ = ["PixelMultiplexer"]
