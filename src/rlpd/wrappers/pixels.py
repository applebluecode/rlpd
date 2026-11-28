"""Pixel observation and environment wrappers for gymnasium."""

from __future__ import annotations

from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Dict

from rlpd.wrappers.frame_stack import FrameStack
from rlpd.wrappers.repeat_action import RepeatAction
from rlpd.wrappers.universal_seed import UniversalSeed


class PixelObservationWrapper(gym.Wrapper):
    """Expose rendered frames as dictionary observations.

    Gymnasium 1.x renamed the old ``PixelObservationWrapper`` to
    ``AddRenderObservation`` and removed its ``render_kwargs`` argument.  This
    local implementation keeps the camera/height/width options needed by
    DMC/V-D4RL environments.
    """

    def __init__(
        self,
        env: gym.Env,
        pixel_keys: Tuple[str, ...] = ("pixels",),
        pixels_only: bool = True,
        render_kwargs: Optional[dict] = None,
    ) -> None:
        super().__init__(env)
        self.pixel_keys = tuple(pixel_keys)
        self.pixels_only = pixels_only
        self.render_kwargs = render_kwargs or {}

        if getattr(env, "render_mode", None) is None:
            raise ValueError(
                "PixelObservationWrapper requires render_mode='rgb_array'."
            )

        # Reset once to make the renderer available, then determine the pixel
        # observation shapes.  The environment is reset again by the caller.
        self.env.reset()
        pixel_spaces = {}
        for key in self.pixel_keys:
            frame = self._render(key)
            pixel_spaces[key] = Box(
                low=0, high=255, shape=frame.shape, dtype=np.uint8
            )

        if pixels_only:
            self.observation_space = Dict(pixel_spaces)
        else:
            base_space = self.env.observation_space
            if isinstance(base_space, Dict):
                spaces = dict(base_space.spaces)
            else:
                spaces = {"state": base_space}
            spaces.update(pixel_spaces)
            self.observation_space = Dict(spaces)

    def _render(self, key: str) -> np.ndarray:
        kwargs = self.render_kwargs.get(key, {})
        try:
            frame = self.env.render(**kwargs)
        except TypeError:
            # Gymnasium wrappers expose render() without keyword arguments;
            # DMC renderers accept height/width/camera_id on the base env.
            try:
                frame = self.env.unwrapped.render(**kwargs)
            except TypeError:
                frame = self.env.render()
        if isinstance(frame, tuple):
            frame = frame[0]
        if frame is None:
            raise RuntimeError("env.render() returned None.")
        return np.asarray(frame)

    def _pixel_observation(self, observation):
        pixels = {key: self._render(key) for key in self.pixel_keys}
        if self.pixels_only:
            return pixels
        if isinstance(observation, dict):
            return {**observation, **pixels}
        return {"state": observation, **pixels}

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return self._pixel_observation(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        observation = self._pixel_observation(observation)
        return observation, reward, terminated, truncated, info


def wrap_pixels(
    env: gym.Env,
    action_repeat: int,
    image_size: int = 84,
    num_stack: Optional[int] = 3,
    camera_id: int = 0,
    pixel_keys: Tuple[str, ...] = ("pixels",),
) -> Tuple[gym.Env, Tuple[str, ...]]:
    if getattr(env, "render_mode", None) is None:
        try:
            env.render_mode = "rgb_array"
        except Exception as exc:
            raise ValueError(
                "Pixel environments must be created with "
                "render_mode='rgb_array'."
            ) from exc

    if action_repeat > 1:
        env = RepeatAction(env, action_repeat)

    env = UniversalSeed(env)
    env = gym.wrappers.RescaleAction(env, -1, 1)

    render_kwargs = {
        key: {
            "height": image_size,
            "width": image_size,
            "camera_id": camera_id,
        }
        for key in pixel_keys
    }
    env = PixelObservationWrapper(
        env,
        pixel_keys=pixel_keys,
        pixels_only=True,
        render_kwargs=render_kwargs,
    )

    if num_stack is not None:
        env = FrameStack(env, num_stack=num_stack)

    env = gym.wrappers.ClipAction(env)
    return env, pixel_keys


__all__ = ["PixelObservationWrapper", "wrap_pixels"]
