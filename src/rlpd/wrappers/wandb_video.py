"""WandB video wrapper with the gymnasium API."""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np


class WANDBVideo(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        name: str = "video",
        pixel_hw: int = 84,
        render_kwargs: Optional[dict] = None,
        max_videos: Optional[int] = None,
    ) -> None:
        super().__init__(env)
        try:
            import wandb
        except ImportError:
            wandb = None
        self._wandb = wandb
        self._name = name
        self._pixel_hw = pixel_hw
        self._render_kwargs = render_kwargs or {}
        self._max_videos = max_videos
        self._video = []

    def _add_frame(self, obs):
        if self._max_videos is not None and self._max_videos <= 0:
            return
        if isinstance(obs, dict) and "pixels" in obs:
            pixels = obs["pixels"]
            if pixels.ndim == 4:
                self._video.append(pixels[..., -1])
            else:
                self._video.append(pixels)
        else:
            try:
                frame = self.env.render(**self._render_kwargs)
            except TypeError:
                try:
                    frame = self.env.unwrapped.render(**self._render_kwargs)
                except TypeError:
                    frame = self.env.render()
            self._video.append(frame)

    def reset(self, **kwargs):
        self._video.clear()
        obs, info = super().reset(**kwargs)
        self._add_frame(obs)
        return obs, info

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = super().step(action)
        self._add_frame(obs)

        if (terminated or truncated) and len(self._video) > 0:
            if self._max_videos is not None:
                self._max_videos -= 1
            if self._wandb is not None:
                video = np.moveaxis(np.stack(self._video), -1, 1)
                if video.shape[1] == 1:
                    video = np.repeat(video, 3, 1)
                video = self._wandb.Video(video, fps=20, format="mp4")
                self._wandb.log({self._name: video}, commit=False)
            self._video.clear()

        return obs, reward, terminated, truncated, info


__all__ = ["WANDBVideo"]
