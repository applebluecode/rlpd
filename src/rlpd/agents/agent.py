"""Base class shared by the PyTorch agents."""

from typing import Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn


class Agent(nn.Module):
    """Base agent holding an actor and exposing action selection helpers.

    The API intentionally mirrors the JAX reference: ``sample_actions`` and
    ``eval_actions`` return NumPy arrays, and the training methods return
    ``(agent, info)`` so that ported training loops can keep the same shape.
    PyTorch updates happen in place, hence the returned agent is ``self``.
    """

    actor: nn.Module

    def __init__(
        self,
        actor: nn.Module,
        rng: Optional[torch.Generator] = None,
    ) -> None:
        super().__init__()
        self.actor = actor
        self.rng = rng if rng is not None else torch.Generator()

    @property
    def device(self) -> torch.device:
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _to_tensor(self, value: Union[np.ndarray, Tensor, float, int]) -> Tensor:
        if isinstance(value, Tensor):
            return value.to(device=self.device, dtype=torch.float32)
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def _to_numpy(self, value: Tensor) -> np.ndarray:
        return value.detach().cpu().numpy()

    def eval_actions(self, observations: Union[np.ndarray, Tensor]) -> np.ndarray:
        """Return the deterministic (mode) action."""
        observations = self._to_tensor(observations)
        with torch.no_grad():
            dist = self.actor(observations, training=False)
            actions = dist.mode
        return self._to_numpy(actions)

    def sample_actions(
        self, observations: Union[np.ndarray, Tensor]
    ) -> Tuple[np.ndarray, "Agent"]:
        """Sample an action from the policy.

        Returns ``(actions, agent)`` to match the reference API.  The agent is
        updated in place, so ``agent`` is simply ``self``.
        """
        observations = self._to_tensor(observations)
        with torch.no_grad():
            dist = self.actor(observations, training=False)
            actions = dist.sample()
        return self._to_numpy(actions), self


__all__ = ["Agent"]
