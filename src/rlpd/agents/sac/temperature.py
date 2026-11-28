"""Learnable temperature for SAC."""

import math

import torch
from torch import Tensor, nn


class Temperature(nn.Module):
    """Temperature parameterized by ``log_temp`` as in the reference."""

    def __init__(self, initial_temperature: float = 1.0) -> None:
        super().__init__()
        self.initial_temperature = initial_temperature
        self.log_temp = nn.Parameter(
            torch.tensor(math.log(initial_temperature), dtype=torch.float32)
        )

    def forward(self) -> Tensor:
        return self.log_temp.exp()


__all__ = ["Temperature"]
