"""D4PG convolutional encoder (PyTorch)."""

from __future__ import annotations

from typing import Sequence

import torch.nn.functional as F
from torch import Tensor, nn


class D4PGEncoder(nn.Module):
    """A stack of convolutions followed by a flatten operation.

    The first convolution is lazy so that the encoder can infer the number of
    input channels from the observation shape.  Call it once before creating
    an optimizer (``DrQLearner.create`` does this automatically).
    """

    def __init__(
        self,
        features: Sequence[int] = (32, 32, 32, 32),
        filters: Sequence[int] = (2, 1, 1, 1),
        strides: Sequence[int] = (2, 1, 1, 1),
        padding: str = "VALID",
    ) -> None:
        super().__init__()
        if not (len(features) == len(filters) == len(strides)):
            raise ValueError("features, filters and strides must have equal length.")

        pad = 0 if padding.upper() == "VALID" else 1
        self.convs = nn.ModuleList()
        in_channels = None
        for i, (out_channels, kernel, stride) in enumerate(
            zip(features, filters, strides)
        ):
            if i == 0:
                conv = nn.LazyConv2d(
                    out_channels,
                    kernel_size=kernel,
                    stride=stride,
                    padding=pad,
                )
            else:
                conv = nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel,
                    stride=stride,
                    padding=pad,
                )
            self.convs.append(conv)
            in_channels = out_channels

    def forward(self, x: Tensor) -> Tensor:
        for conv in self.convs:
            x = F.relu(conv(x))
        return x.flatten(1)


__all__ = ["D4PGEncoder"]
