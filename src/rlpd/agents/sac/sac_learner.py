"""PyTorch implementation of Soft Actor-Critic.

This is a port of ``rlpd/agents/sac/sac_learner.py`` from the JAX reference
implementation.  The update equations and the public API follow the reference
closely; TrainStates are replaced by torch modules and optimizers, and the
immutable ``agent.replace(...)`` calls become in-place updates that still
return ``(self, info)`` for compatibility with the original training loop.
"""

import math
from contextlib import contextmanager
from functools import partial
from typing import Any, Dict, Generator, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from rlpd.agents.agent import Agent
from rlpd.agents.sac.temperature import Temperature
from rlpd.data.dataset import DatasetDict
from rlpd.distributions import TanhNormal
from rlpd.networks import (
    MLP,
    Ensemble,
    MLPResNetV2,
    StateActionValue,
    subsample_ensemble,
)

Info = Dict[str, float]


def _space_dim(space: Any) -> int:
    """Return the flattened dimension of a gym/gymnasium-like space."""
    shape = getattr(space, "shape", None)
    if shape is not None and len(shape) > 0:
        return int(math.prod(shape))
    if hasattr(space, "n"):
        return int(space.n)
    if shape is not None:
        return 1
    raise ValueError(f"Cannot infer dimension of space {space!r}.")


def _action_dim(space: Any) -> int:
    shape = getattr(space, "shape", None)
    if shape is not None and len(shape) > 0:
        return int(shape[-1])
    if hasattr(space, "n"):
        return int(space.n)
    raise ValueError(f"Cannot infer action dimension of space {space!r}.")


@contextmanager
def _frozen(module: nn.Module) -> Generator[None, None, None]:
    """Temporarily stop gradients w.r.t. a module's parameters.

    Gradients still flow through the module's inputs (the actions sampled by
    the actor), which is exactly what the actor update needs.
    """
    requires_grad = [param.requires_grad for param in module.parameters()]
    try:
        for param in module.parameters():
            param.requires_grad_(False)
        yield
    finally:
        for param, value in zip(module.parameters(), requires_grad):
            param.requires_grad_(value)


def _copy_parameters(source: nn.Module, target: nn.Module) -> None:
    with torch.no_grad():
        for src, dst in zip(source.parameters(), target.parameters()):
            dst.copy_(src)


def decay_mask_fn(params: Union[nn.Module, Dict[str, Tensor]]) -> Dict[str, bool]:
    """PyTorch analogue of the reference ``decay_mask_fn``.

    Returns ``True`` for parameters that should receive weight decay, i.e.
    everything except biases (matching the JAX path-based mask).
    """
    if isinstance(params, nn.Module):
        return {
            name: not name.endswith("bias")
            for name, param in params.named_parameters()
            if param.requires_grad
        }
    return {name: not name.endswith("bias") for name in params}


def _decay_and_no_decay_params(module: nn.Module) -> Tuple[list, list]:
    decay, no_decay = [], []
    mask = decay_mask_fn(module)
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        (decay if mask[name] else no_decay).append(param)
    return decay, no_decay


class SACLearner(Agent):
    """Soft Actor-Critic with optional REDQ ensembling."""

    def __init__(
        self,
        actor: nn.Module,
        critic: Ensemble,
        target_critic: Ensemble,
        temp: Temperature,
        actor_optimizer: torch.optim.Optimizer,
        critic_optimizer: torch.optim.Optimizer,
        temp_optimizer: torch.optim.Optimizer,
        tau: float,
        discount: float,
        target_entropy: float,
        num_qs: int,
        num_min_qs: Optional[int],
        backup_entropy: bool,
        rng: Optional[torch.Generator] = None,
    ) -> None:
        super().__init__(actor=actor, rng=rng)
        self.critic = critic
        self.target_critic = target_critic
        self.temp = temp
        self.actor_optimizer = actor_optimizer
        self.critic_optimizer = critic_optimizer
        self.temp_optimizer = temp_optimizer

        self.tau = tau
        self.discount = discount
        self.target_entropy = target_entropy
        self.num_qs = num_qs
        self.num_min_qs = num_min_qs
        self.backup_entropy = backup_entropy

        self.target_critic.requires_grad_(False)

    @classmethod
    def create(
        cls,
        seed: int,
        observation_space: Any,
        action_space: Any,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        temp_lr: float = 3e-4,
        hidden_dims: Sequence[int] = (256, 256),
        discount: float = 0.99,
        tau: float = 0.005,
        num_qs: int = 2,
        num_min_qs: Optional[int] = None,
        critic_dropout_rate: Optional[float] = None,
        critic_weight_decay: Optional[float] = None,
        critic_layer_norm: bool = False,
        target_entropy: Optional[float] = None,
        init_temperature: float = 1.0,
        backup_entropy: bool = True,
        use_pnorm: bool = False,
        use_critic_resnet: bool = False,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "SACLearner":
        """Create an SAC learner.

        The signature matches the JAX reference.  ``device`` is an additional
        optional argument; when provided the modules are moved there before
        the optimizers are created.
        """
        observation_dim = _space_dim(observation_space)
        action_dim = _action_dim(action_space)

        if target_entropy is None:
            target_entropy = -action_dim / 2

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        rng = torch.Generator()
        rng.manual_seed(seed)

        # Actor ------------------------------------------------------------
        actor_base_cls = partial(
            MLP,
            input_dim=observation_dim,
            hidden_dims=hidden_dims,
            activate_final=True,
            use_pnorm=use_pnorm,
        )
        actor = TanhNormal(actor_base_cls, action_dim)

        # Critic -----------------------------------------------------------
        if use_critic_resnet:
            critic_base_cls = partial(
                MLPResNetV2,
                input_dim=observation_dim + action_dim,
                num_blocks=1,
            )
        else:
            critic_base_cls = partial(
                MLP,
                input_dim=observation_dim + action_dim,
                hidden_dims=hidden_dims,
                activate_final=True,
                dropout_rate=critic_dropout_rate,
                use_layer_norm=critic_layer_norm,
                use_pnorm=use_pnorm,
            )
        critic_cls = partial(StateActionValue, base_cls=critic_base_cls)
        critic = Ensemble(critic_cls, num=num_qs)

        target_num_qs = num_min_qs or num_qs
        target_critic = Ensemble(critic_cls, num=target_num_qs)

        # Initialize the target networks from (a random subset of) the critic.
        indices = (
            list(range(num_qs))
            if target_num_qs == num_qs
            else torch.randperm(num_qs, generator=rng)[:target_num_qs].tolist()
        )
        for target_net, source_index in zip(target_critic.networks, indices):
            _copy_parameters(critic.networks[source_index], target_net)

        # Temperature ------------------------------------------------------
        temp = Temperature(init_temperature)

        if device is not None:
            device = torch.device(device)
            actor = actor.to(device)
            critic = critic.to(device)
            target_critic = target_critic.to(device)
            temp = temp.to(device)

        actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        temp_optimizer = torch.optim.Adam(temp.parameters(), lr=temp_lr)

        if critic_weight_decay is not None:
            decay_params, no_decay_params = _decay_and_no_decay_params(critic)
            param_groups = []
            if decay_params:
                param_groups.append(
                    {"params": decay_params, "weight_decay": critic_weight_decay}
                )
            if no_decay_params:
                param_groups.append(
                    {"params": no_decay_params, "weight_decay": 0.0}
                )
            critic_optimizer = torch.optim.AdamW(param_groups, lr=critic_lr)
        else:
            critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_lr)

        return cls(
            actor=actor,
            critic=critic,
            target_critic=target_critic,
            temp=temp,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            temp_optimizer=temp_optimizer,
            tau=tau,
            discount=discount,
            target_entropy=target_entropy,
            num_qs=num_qs,
            num_min_qs=num_min_qs,
            backup_entropy=backup_entropy,
            rng=rng,
        )

    # ------------------------------------------------------------------
    # Batch helpers
    # ------------------------------------------------------------------
    def _prepare_batch(self, batch: DatasetDict) -> Dict[str, Any]:
        prepared: Dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, dict):
                prepared[key] = self._prepare_batch(value)
                continue
            tensor = self._to_tensor(value)
            if key in ("rewards", "masks", "dones"):
                tensor = tensor.reshape(-1)
            prepared[key] = tensor
        return prepared

    @staticmethod
    def _slice_batch(batch: Dict[str, Any], start: int, end: int) -> Dict[str, Any]:
        sliced: Dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, dict):
                sliced[key] = SACLearner._slice_batch(value, start, end)
            else:
                sliced[key] = value[start:end]
        return sliced

    def _target_indices(self) -> list:
        return subsample_ensemble(
            self.critic,
            num_sample=min(self.num_min_qs or self.num_qs, len(self.target_critic)),
            generator=self.rng,
        )[0]

    # ------------------------------------------------------------------
    # Updates
    # ------------------------------------------------------------------
    def update_actor(self, batch: DatasetDict) -> Tuple["SACLearner", Info]:
        batch = self._prepare_batch(batch)
        observations = batch["observations"]

        self.actor.train()
        dist = self.actor(observations)
        actions = dist.rsample()
        log_probs = dist.log_prob(actions)

        with _frozen(self.critic), _frozen(self.temp):
            qs = self.critic(observations, actions, training=True)
            q = qs.mean(dim=0)
            temperature = self.temp().detach()
            actor_loss = (log_probs * temperature - q).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        info = {
            "actor_loss": actor_loss.detach().item(),
            "entropy": -log_probs.detach().mean().item(),
        }
        return self, info

    def update_temperature(self, entropy: float) -> Tuple["SACLearner", Info]:
        entropy_tensor = self._to_tensor(entropy)
        temperature = self.temp()
        temp_loss = temperature * (entropy_tensor - self.target_entropy).mean()

        self.temp_optimizer.zero_grad(set_to_none=True)
        temp_loss.backward()
        self.temp_optimizer.step()

        info = {
            "temperature": temperature.detach().item(),
            "temperature_loss": temp_loss.detach().item(),
        }
        return self, info

    def update_critic(self, batch: DatasetDict) -> Tuple["SACLearner", Info]:
        batch = self._prepare_batch(batch)
        observations = batch["observations"]
        actions = batch["actions"]

        with torch.no_grad():
            dist = self.actor(batch["next_observations"], training=False)
            next_actions = dist.rsample()

            # The target ensemble has ``num_min_qs or num_qs`` members.  It
            # tracks a random subset of the critic, as in REDQ.
            indices = self._target_indices()
            next_qs = torch.stack(
                [
                    target_net(batch["next_observations"], next_actions, training=True)
                    for target_net in self.target_critic.networks
                ],
                dim=0,
            )
            next_q = next_qs.min(dim=0).values

            target_q = batch["rewards"] + self.discount * batch["masks"] * next_q

            if self.backup_entropy:
                next_log_probs = dist.log_prob(next_actions)
                target_q = target_q - (
                    self.discount
                    * batch["masks"]
                    * self.temp().detach()
                    * next_log_probs
                )

        self.critic.train()
        qs = self.critic(observations, actions, training=True)
        critic_loss = (qs - target_q.unsqueeze(0)).pow(2).mean()

        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        # Polyak-average the target networks.  Each target member tracks the
        # critic member selected by ``indices``.
        with torch.no_grad():
            for target_net, source_index in zip(self.target_critic.networks, indices):
                source_net = self.critic.networks[source_index]
                for target_param, source_param in zip(
                    target_net.parameters(), source_net.parameters()
                ):
                    target_param.lerp_(source_param, self.tau)

        info = {
            "critic_loss": critic_loss.detach().item(),
            "q": qs.detach().mean().item(),
        }
        return self, info

    def update(
        self, batch: DatasetDict, utd_ratio: int
    ) -> Tuple["SACLearner", Info]:
        """Run one update, using ``utd_ratio`` critic updates per actor update."""
        if utd_ratio < 1:
            raise ValueError(f"utd_ratio must be >= 1, got {utd_ratio}.")

        batch = self._prepare_batch(batch)
        observations = batch["observations"]
        if isinstance(observations, dict):
            batch_size = next(iter(observations.values())).shape[0]
        else:
            batch_size = observations.shape[0]
        if batch_size % utd_ratio != 0:
            raise ValueError(
                f"Batch size {batch_size} is not divisible by utd_ratio "
                f"{utd_ratio}."
            )
        mini_batch_size = batch_size // utd_ratio

        critic_info: Info = {}
        mini_batch: Dict[str, Any] = batch
        for i in range(utd_ratio):
            mini_batch = self._slice_batch(
                batch,
                mini_batch_size * i,
                mini_batch_size * (i + 1),
            )
            _, critic_info = self.update_critic(mini_batch)

        _, actor_info = self.update_actor(mini_batch)
        _, temp_info = self.update_temperature(actor_info["entropy"])

        return self, {**actor_info, **critic_info, **temp_info}


__all__ = ["SACLearner", "decay_mask_fn"]
