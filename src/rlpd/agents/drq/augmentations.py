"""Image augmentation utilities for DrQ."""

from __future__ import annotations


import torch
import torch.nn.functional as F
from torch import Tensor


def random_crop(images: Tensor, padding: int = 4) -> Tensor:
    """Apply an independent random crop to every image in a NHWC batch."""
    if images.ndim != 4:
        raise ValueError(f"Expected NHWC images with 4 dims, got {images.shape}.")
    batch, height, width, channels = images.shape
    padded = F.pad(
        images,
        (0, 0, padding, padding, padding, padding),
        mode="replicate",
    )

    crops = []
    for i in range(batch):
        top = int(torch.randint(0, 2 * padding + 1, ()).item())
        left = int(torch.randint(0, 2 * padding + 1, ()).item())
        crops.append(padded[i, top : top + height, left : left + width])
    return torch.stack(crops, dim=0)


def batched_random_crop(
    observations: dict,
    pixel_key: str,
    padding: int = 4,
) -> dict:
    observations = dict(observations)
    observations[pixel_key] = random_crop(observations[pixel_key], padding)
    return observations


def data_augmentation_fn(
    pixel_keys: tuple,
    depth_keys: tuple = (),
    padding: int = 4,
):
    """Build a DrQ augmentation function for a dictionary observation."""

    def augment(observations: dict) -> dict:
        observations = dict(observations)
        for i, pixel_key in enumerate(pixel_keys):
            depth_key = depth_keys[i] if i < len(depth_keys) else None
            observations = batched_random_crop(
                observations, pixel_key, padding=padding
            )
            if depth_key is not None:
                observations = batched_random_crop(
                    observations, depth_key, padding=padding
                )
        return observations

    return augment


__all__ = ["random_crop", "batched_random_crop", "data_augmentation_fn"]
