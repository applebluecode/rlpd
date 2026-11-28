"""Small utilities shared by the training scripts."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

# Default Minari dataset for common Gymnasium / Gymnasium-Robotics ids.
# Locomotion data currently lives under the `mujoco/` namespace while the
# D4RL maze/adroit ports live under `D4RL/`.
MINARI_DATASET_PRESETS = {
    "halfcheetah": "mujoco/halfcheetah/expert-v0",
    "hopper": "mujoco/hopper/expert-v0",
    "walker2d": "mujoco/walker2d/expert-v0",
    "humanoidstandup": "mujoco/humanoidstandup/expert-v0",
    "humanoid": "mujoco/humanoid/expert-v0",
    "inverteddoublependulum": "mujoco/inverteddoublependulum/expert-v0",
    "invertedpendulum": "mujoco/invertedpendulum/expert-v0",
    "pusher": "mujoco/pusher/expert-v0",
    "reacher": "mujoco/reacher/expert-v0",
    "swimmer": "mujoco/swimmer/expert-v0",
    "ant-v": "mujoco/ant/expert-v0",
    "antmaze": "D4RL/antmaze/umaze-v2",
    "pointmaze": "D4RL/pointmaze/umaze-v2",
    "adroithandpen": "D4RL/pen/expert-v2",
    "adroithanddoor": "D4RL/door/expert-v2",
    "adroithandhammer": "D4RL/hammer/expert-v2",
    "adroithandrelocate": "D4RL/relocate/expert-v2",
    "kitchen": "D4RL/kitchen/complete-v2",
    "fourrooms": "D4RL/minigrid/fourrooms-v0",
}


def default_minari_dataset_id(env_id: str) -> str:
    """Best-effort Minari dataset id for a Gymnasium environment id."""
    name = env_id.lower()
    for token in sorted(MINARI_DATASET_PRESETS, key=len, reverse=True):
        if token in name:
            return MINARI_DATASET_PRESETS[token]
    raise ValueError(
        f"No default Minari dataset for {env_id!r}; pass --dataset_id explicitly."
    )


def register_optional_envs(env_id: Optional[str] = None) -> None:
    """Import optional gymnasium environment plugins when available."""
    name = (env_id or "").lower()
    robotics_tokens = (
        "antmaze",
        "pointmaze",
        "adroit",
        "kitchen",
        "fetch",
        "shadow",
        "franka",
        "hand",
        "door",
        "hammer",
        "relocate",
    )
    if env_id is None or any(token in name for token in robotics_tokens):
        try:
            import gymnasium_robotics  # noqa: F401
        except ImportError:
            pass
    if env_id is None or "minigrid" in name:
        try:
            import minigrid  # noqa: F401
        except ImportError:
            pass


def record_episode_statistics(env, size: int):
    """Create RecordEpisodeStatistics across gymnasium 1.x versions."""
    import gymnasium as gym

    try:
        return gym.wrappers.RecordEpisodeStatistics(env, buffer_length=size)
    except TypeError:
        return gym.wrappers.RecordEpisodeStatistics(env, deque_size=size)


def load_config(path: str) -> Dict[str, Any]:
    """Load a Python config file exposing ``get_config()``."""
    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        candidates = [
            Path.cwd() / config_path,
            Path(__file__).resolve().parents[2] / config_path,
        ]
        config_path = next(
            (candidate for candidate in candidates if candidate.exists()),
            candidates[0],
        )
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    spec = importlib.util.spec_from_file_location("_rlpd_config", config_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load config from {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "get_config"):
        raise AttributeError(f"{config_path} does not define get_config().")
    return dict(module.get_config())


def _interleave(first, second):
    if first is None or len(first) == 0:
        return second
    if second is None or len(second) == 0:
        return first

    total = len(first) + len(second)
    common = min(len(first), len(second))

    if isinstance(first, np.ndarray):
        dtype = np.result_type(first.dtype, second.dtype)
        output = np.empty((total, *first.shape[1:]), dtype=dtype)
    else:
        import torch

        if isinstance(first, torch.Tensor):
            output = first.new_empty((total, *first.shape[1:]))
        else:
            output = np.empty((total, *np.asarray(first).shape[1:]))

    output[0 : 2 * common : 2] = first[:common]
    output[1 : 2 * common : 2] = second[:common]
    if len(first) > common:
        output[2 * common :] = first[common:]
    elif len(second) > common:
        output[2 * common :] = second[common:]
    return output


def combine(one: Optional[dict], other: Optional[dict]) -> dict:
    """Interleave two batches, recursively for nested observation dicts."""
    if one is None:
        return other or {}
    if other is None:
        return one

    combined = {}
    for key in one:
        if isinstance(one[key], dict) and isinstance(other.get(key), dict):
            combined[key] = combine(one[key], other[key])
        else:
            combined[key] = _interleave(one[key], other.get(key))
    return combined


def flatten_info(info: dict) -> dict:
    """Convert tensor/scalar values to plain floats for logging."""
    result = {}
    for key, value in info.items():
        if hasattr(value, "item"):
            value = value.item()
        result[key] = float(value) if isinstance(value, (int, float)) else value
    return result


__all__ = [
    "MINARI_DATASET_PRESETS",
    "combine",
    "default_minari_dataset_id",
    "flatten_info",
    "load_config",
    "record_episode_statistics",
    "register_optional_envs",
]
