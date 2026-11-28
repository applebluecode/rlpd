import gymnasium as gym
from gymnasium.wrappers import FlattenObservation

from rlpd.wrappers.frame_stack import FrameStack
from rlpd.wrappers.pixels import PixelObservationWrapper, wrap_pixels
from rlpd.wrappers.repeat_action import RepeatAction
from rlpd.wrappers.single_precision import SinglePrecision
from rlpd.wrappers.universal_seed import UniversalSeed
from rlpd.wrappers.wandb_video import WANDBVideo


def wrap_gym(env: gym.Env, rescale_actions: bool = True) -> gym.Env:
    env = SinglePrecision(env)
    env = UniversalSeed(env)
    if rescale_actions:
        env = gym.wrappers.RescaleAction(env, -1, 1)

    if isinstance(env.observation_space, gym.spaces.Dict):
        env = FlattenObservation(env)

    env = gym.wrappers.ClipAction(env)
    return env


__all__ = [
    "FrameStack",
    "PixelObservationWrapper",
    "RepeatAction",
    "SinglePrecision",
    "UniversalSeed",
    "WANDBVideo",
    "wrap_gym",
    "wrap_pixels",
]
