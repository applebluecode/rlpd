"""PyTorch DrQ / pixel SAC learner."""

from __future__ import annotations

import copy
from functools import partial
from typing import Any, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from rlpd.agents.drq.augmentations import data_augmentation_fn
from rlpd.agents.sac.sac_learner import SACLearner
from rlpd.agents.sac.temperature import Temperature
from rlpd.data.dataset import DatasetDict
from rlpd.distributions import TanhNormal
from rlpd.networks import (
    D4PGEncoder,
    Ensemble,
    MLP,
    PixelMultiplexer,
    StateActionValue,
)


def _space_sample_with_batch(space: gym.Space) -> Any:
    """Sample a space and add a leading batch dimension to every leaf."""
    if isinstance(space, gym.spaces.Dict):
        return {
            key: _space_sample_with_batch(subspace)
            for key, subspace in space.spaces.items()
        }
    sample = space.sample()
    if isinstance(sample, np.ndarray):
        return sample[None, ...]
    return np.asarray([sample])


def _copy_parameters(source: nn.Module, target: nn.Module) -> None:
    with torch.no_grad():
        for src, dst in zip(source.parameters(), target.parameters()):
            dst.copy_(src)


class DrQLearner(SACLearner):
    """SAC with pixel encoders, random-crop augmentation and encoder sharing."""

    def __init__(
        self,
        *args: Any,
        pixel_keys: Tuple[str, ...] = ("pixels",),
        num_stack: int = 1,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.pixel_keys = tuple(pixel_keys)
        self.num_stack = int(num_stack)
        self._pixel_channels = {}

    @classmethod
    def create(
        cls,
        seed: int,
        observation_space: gym.Space,
        action_space: gym.Space,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        temp_lr: float = 3e-4,
        cnn_features: Sequence[int] = (32, 32, 32, 32),
        cnn_filters: Sequence[int] = (3, 3, 3, 3),
        cnn_strides: Sequence[int] = (2, 1, 1, 1),
        cnn_padding: str = "VALID",
        latent_dim: int = 50,
        encoder: str = "d4pg",
        hidden_dims: Sequence[int] = (256, 256),
        discount: float = 0.99,
        tau: float = 0.005,
        num_qs: int = 2,
        num_min_qs: Optional[int] = None,
        critic_dropout_rate: Optional[float] = None,
        critic_layer_norm: bool = False,
        target_entropy: Optional[float] = None,
        init_temperature: float = 1.0,
        backup_entropy: bool = True,
        pixel_keys: Tuple[str, ...] = ("pixels",),
        depth_keys: Tuple[str, ...] = (),
        num_stack: int = 1,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "DrQLearner":
        if not isinstance(observation_space, gym.spaces.Dict):
            raise TypeError(
                "DrQLearner requires a gymnasium Dict observation space, "
                f"got {type(observation_space)}."
            )

        pixel_keys = tuple(pixel_keys)
        for key in pixel_keys:
            if key not in observation_space.spaces:
                raise KeyError(
                    f"pixel key {key!r} not found in observation space "
                    f"{tuple(observation_space.spaces)}"
                )

        pixel_channels = {}
        for key in pixel_keys:
            pixel_shape = observation_space.spaces[key].shape
            if pixel_shape[-1] % num_stack != 0:
                raise ValueError(
                    f"Pixel dimension {pixel_shape[-1]} of {key!r} is not "
                    f"divisible by num_stack={num_stack}."
                )
            pixel_channels[key] = pixel_shape[-1] // num_stack

        action_dim = int(np.prod(action_space.shape)) if action_space.shape else int(action_space.n)
        if target_entropy is None:
            target_entropy = -action_dim / 2

        action_sample = _space_sample_with_batch(action_space)
        observation_sample = _space_sample_with_batch(observation_space)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        rng = torch.Generator()
        rng.manual_seed(seed)

        if encoder != "d4pg":
            raise NotImplementedError(f"Unsupported encoder: {encoder}")

        encoder_cls = partial(
            D4PGEncoder,
            features=cnn_features,
            filters=cnn_filters,
            strides=cnn_strides,
            padding=cnn_padding,
        )

        actor_base_cls = partial(MLP, hidden_dims=hidden_dims, activate_final=True)
        actor_net_cls = partial(
            TanhNormal, base_cls=actor_base_cls, action_dim=action_dim
        )
        state_dim = None
        if "state" in observation_space.spaces:
            state_space = observation_space.spaces["state"]
            state_dim = int(np.prod(state_space.shape)) if state_space.shape else int(state_space.n)

        actor = PixelMultiplexer(
            encoder_cls=encoder_cls,
            network_cls=actor_net_cls,
            latent_dim=latent_dim,
            stop_gradient=True,
            pixel_keys=pixel_keys,
            depth_keys=depth_keys,
            state_dim=state_dim,
        )

        critic_base_cls = partial(
            MLP,
            hidden_dims=hidden_dims,
            activate_final=True,
            dropout_rate=critic_dropout_rate,
            use_layer_norm=critic_layer_norm,
        )
        critic_net_cls = partial(
            Ensemble,
            net_cls=partial(StateActionValue, base_cls=critic_base_cls),
            num=num_qs,
        )
        critic = PixelMultiplexer(
            encoder_cls=encoder_cls,
            network_cls=critic_net_cls,
            latent_dim=latent_dim,
            stop_gradient=False,
            pixel_keys=pixel_keys,
            depth_keys=depth_keys,
            state_dim=state_dim,
        )

        # Materialize lazy convolution/projection layers before creating the
        # optimizers, mirroring the reference's explicit parameter init.
        with torch.no_grad():
            actor(observation_sample, training=False)
            critic(observation_sample, action_sample, training=False)

        target_critic = copy.deepcopy(critic)
        _copy_parameters(critic, target_critic)

        temp = Temperature(init_temperature)

        if device is not None:
            device = torch.device(device)
            actor = actor.to(device)
            critic = critic.to(device)
            target_critic = target_critic.to(device)
            temp = temp.to(device)

        actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_lr)
        temp_optimizer = torch.optim.Adam(temp.parameters(), lr=temp_lr)

        # Share the critic encoder with the actor initially.
        learner = cls(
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
            pixel_keys=pixel_keys,
            num_stack=num_stack,
        )
        learner._pixel_channels = pixel_channels
        learner._share_encoder()
        return learner

    def _share_encoder(self) -> None:
        if not isinstance(self.actor, PixelMultiplexer) or not isinstance(
            self.critic, PixelMultiplexer
        ):
            return
        with torch.no_grad():
            for actor_param, critic_param in zip(
                self.actor.encoder_parameters(),
                self.critic.encoder_parameters(),
            ):
                actor_param.copy_(critic_param)

    def _unpack(self, batch: DatasetDict) -> DatasetDict:
        observations = dict(batch["observations"])
        next_observations = dict(batch.get("next_observations", {}))

        for pixel_key in self.pixel_keys:
            if pixel_key not in next_observations:
                channels = self._pixel_channels.get(pixel_key, 1)
                obs_pixels = observations[pixel_key]
                observations[pixel_key] = obs_pixels[..., :-channels]
                next_observations[pixel_key] = obs_pixels[..., channels:]

        batch = dict(batch)
        batch["observations"] = observations
        batch["next_observations"] = next_observations
        return batch

    def update(
        self, batch: DatasetDict, utd_ratio: int
    ) -> Tuple["DrQLearner", dict]:
        batch = self._prepare_batch(batch)

        needs_unpack = any(
            pixel_key not in batch.get("next_observations", {})
            for pixel_key in self.pixel_keys
        )
        if needs_unpack:
            batch = self._unpack(batch)

        self._share_encoder()

        augment = data_augmentation_fn(self.pixel_keys)
        batch["observations"] = augment(batch["observations"])
        batch["next_observations"] = augment(batch["next_observations"])

        return super().update(batch, utd_ratio)

    def update_critic(self, batch: DatasetDict) -> Tuple["DrQLearner", dict]:
        batch = self._prepare_batch(batch)
        observations = batch["observations"]
        actions = batch["actions"]
        next_observations = batch["next_observations"]

        with torch.no_grad():
            dist = self.actor(next_observations, training=False)
            next_actions = dist.rsample()
            next_qs = self.target_critic(
                next_observations, next_actions, training=True
            )

            if (
                self.num_min_qs is not None
                and 0 < self.num_min_qs < next_qs.shape[0]
            ):
                indices = torch.randperm(
                    next_qs.shape[0], generator=self.rng
                )[: self.num_min_qs]
                next_q = next_qs[indices].min(dim=0).values
            else:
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

        qs = self.critic(observations, actions, training=True)
        critic_loss = (qs - target_q.unsqueeze(0)).pow(2).mean()

        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        with torch.no_grad():
            for target_param, source_param in zip(
                self.target_critic.parameters(), self.critic.parameters()
            ):
                target_param.lerp_(source_param, self.tau)

        info = {
            "critic_loss": critic_loss.detach().item(),
            "q": qs.detach().mean().item(),
        }
        return self, info


__all__ = ["DrQLearner"]
