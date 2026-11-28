"""Base class shared by the PyTorch agents."""

from typing import Any, Optional, Tuple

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

    def _to_tensor(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: self._to_tensor(item) for key, item in value.items()}
        if isinstance(value, Tensor):
            return value.to(device=self.device, dtype=torch.float32)
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def _to_numpy(self, value: Tensor) -> np.ndarray:
        return value.detach().cpu().numpy()

    def _add_batch_dim(self, value: Any) -> Any:
        """Add a leading batch dimension to a single observation.

        Gymnasium observations are unbatched.  Flat state observations have
        shape ``(obs_dim,)`` and HWC pixel observations have shape
        ``(height, width, channels)``; both need a batch dimension before the
        policy network.
        """
        if isinstance(value, dict):
            return {key: self._add_batch_dim(item) for key, item in value.items()}
        if isinstance(value, Tensor) and value.ndim in (1, 3):
            return value.unsqueeze(0)
        return value

    def _needs_batch_dim(self, value: Any) -> bool:
        if isinstance(value, dict):
            return any(self._needs_batch_dim(item) for item in value.values())
        return isinstance(value, Tensor) and value.ndim in (1, 3)

    def _prepare_observation(self, observations: Any):
        observations = self._to_tensor(observations)
        needs_batch_dim = self._needs_batch_dim(observations)
        return self._add_batch_dim(observations), needs_batch_dim

    @staticmethod
    def _maybe_squeeze(value: Tensor) -> Tensor:
        return value.squeeze(0) if value.ndim > 0 else value

    def eval_actions(self, observations: Any) -> np.ndarray:
        """Return the deterministic (mode) action."""
        observations, single = self._prepare_observation(observations)
        with torch.no_grad():
            dist = self.actor(observations, training=False)
            actions = dist.mode
        if single:
            actions = self._maybe_squeeze(actions)
        return self._to_numpy(actions)

    def sample_actions(
        self, observations: Any
    ) -> Tuple[np.ndarray, "Agent"]:
        """Sample an action from the policy.

        Returns ``(actions, agent)`` to match the reference API.  The agent is
        updated in place, so ``agent`` is simply ``self``.
        """
        observations, single = self._prepare_observation(observations)
        with torch.no_grad():
            dist = self.actor(observations, training=False)
            actions = dist.sample()
        if single:
            actions = self._maybe_squeeze(actions)
        return self._to_numpy(actions), self


__all__ = ["Agent"]
