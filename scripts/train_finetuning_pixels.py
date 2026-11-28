#!/usr/bin/env python
"""Online + offline DrQ/RLPD training with gymnasium pixel environments."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import gymnasium as gym
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from rlpd import agents  # noqa: E402
from rlpd.data import (  # noqa: E402
    MemoryEfficientReplayBuffer,
    ReplayBuffer,
    VD4RLDataset,
)
from rlpd.evaluation import evaluate  # noqa: E402
from rlpd.utils import (  # noqa: E402
    combine,
    flatten_info,
    load_config,
    record_episode_statistics,
)
from rlpd.wrappers import wrap_pixels  # noqa: E402

PLANET_ACTION_REPEAT = {
    "cartpole-swingup-v0": 8,
    "reacher-easy-v0": 4,
    "cheetah-run-v0": 4,
    "finger-spin-v0": 2,
    "ball_in_cup-catch-v0": 4,
    "walker-walk-v0": 2,
}


def make_pixel_env(env_name: str, image_size: int, action_repeat: int, num_stack: int):
    env = gym.make(env_name, render_mode="rgb_array")
    env, pixel_keys = wrap_pixels(
        env,
        action_repeat=action_repeat,
        image_size=image_size,
        num_stack=num_stack,
        camera_id=0,
    )
    return env, pixel_keys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_name", default="rlpd_pixels")
    parser.add_argument("--env_name", default="cheetah-run-v0")
    parser.add_argument("--config", default="configs/rlpd_pixels_config.py")
    parser.add_argument("--dataset_level", default="expert")
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--dataset_size", type=int, default=500_000)
    parser.add_argument(
        "--dataset", default="none", choices=("none", "vd4rl")
    )
    parser.add_argument("--offline_ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--log_interval", type=int, default=1000)
    parser.add_argument("--eval_interval", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_steps", type=int, default=500_000)
    parser.add_argument("--start_training", type=int, default=1_000)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--num_stack", type=int, default=3)
    parser.add_argument("--replay_buffer_size", type=int, default=None)
    parser.add_argument("--action_repeat", type=int, default=None)
    parser.add_argument(
        "--memory_efficient",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--utd_ratio", type=int, default=1)
    parser.add_argument("--tqdm", action="store_true")
    parser.add_argument("--save_video", action="store_true")
    parser.add_argument("--save_dir", default="logs/pixels")
    parser.add_argument("--device", default=None)
    parser.add_argument("--use_wandb", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    config.pop("model_cls", None)
    # Pixel training is always DrQ.
    agent_cls = agents.DrQLearner

    action_repeat = args.action_repeat or PLANET_ACTION_REPEAT.get(
        args.env_name, 2
    )

    if args.dataset == "none" and args.offline_ratio > 0:
        print("No offline dataset requested; setting offline_ratio=0.")
        args.offline_ratio = 0.0

    env, pixel_keys = make_pixel_env(
        args.env_name, args.image_size, action_repeat, args.num_stack
    )
    env = record_episode_statistics(env, 1)
    env.reset(seed=args.seed)
    env.action_space.seed(args.seed)

    eval_env, _ = make_pixel_env(
        args.env_name, args.image_size, action_repeat, args.num_stack
    )
    eval_env.reset(seed=args.seed + 42)

    ds = None
    if args.dataset == "vd4rl":
        ds = VD4RLDataset(
            env,
            args.dataset_level,
            pixel_keys=pixel_keys,
            capacity=args.dataset_size,
            dataset_path=args.dataset_path,
            num_stack=args.num_stack,
        )

    replay_buffer_size = args.replay_buffer_size or args.max_steps // action_repeat
    if args.memory_efficient:
        replay_buffer = MemoryEfficientReplayBuffer(
            env.observation_space,
            env.action_space,
            replay_buffer_size,
            num_stack=args.num_stack,
        )
    else:
        replay_buffer = ReplayBuffer(
            env.observation_space,
            env.action_space,
            replay_buffer_size,
        )
    replay_buffer.seed(args.seed)

    total_batch = int(args.batch_size * args.utd_ratio)
    online_size = int(total_batch * (1.0 - args.offline_ratio))
    offline_size = total_batch - online_size
    online_iterator = None
    if online_size > 0:
        online_iterator = replay_buffer.get_iterator(
            sample_args={
                "batch_size": online_size,
                "pack_obs_and_next_obs": True,
            }
        )
    offline_iterator = None
    if ds is not None and offline_size > 0:
        offline_iterator = ds.get_iterator(
            sample_args={
                "batch_size": offline_size,
                "pack_obs_and_next_obs": True,
            }
        )

    agent = agent_cls.create(
        args.seed,
        env.observation_space,
        env.action_space,
        pixel_keys=pixel_keys,
        num_stack=args.num_stack,
        device=args.device,
        **config,
    )

    wandb_run = None
    if args.use_wandb:
        try:
            import wandb

            wandb_run = wandb.init(project=args.project_name, config=vars(args))
        except ImportError:
            print("wandb is not installed; continuing without it.")

    def log(metrics: dict, step: int, prefix: str) -> None:
        metrics = flatten_info(metrics)
        if wandb_run is not None:
            wandb_run.log(
                {f"{prefix}/{key}": value for key, value in metrics.items()},
                step=step,
            )

    if args.save_dir is not None:
        os.makedirs(args.save_dir, exist_ok=True)

    observation, info = env.reset(seed=args.seed)
    for i in tqdm(
        range(1, args.max_steps // action_repeat + 1),
        smoothing=0.1,
        disable=not args.tqdm,
    ):
        if i < args.start_training:
            action = env.action_space.sample()
        else:
            action, agent = agent.sample_actions(observation)

        next_observation, reward, terminated, truncated, info = env.step(action)
        mask = 1.0 - float(terminated)
        done = terminated or truncated

        replay_buffer.insert(
            dict(
                observations=observation,
                actions=action,
                rewards=reward,
                masks=mask,
                dones=done,
                next_observations=next_observation,
            )
        )
        observation = next_observation

        if done:
            if "episode" in info:
                log(
                    {
                        "return": info["episode"]["r"],
                        "length": info["episode"]["l"],
                    },
                    i * action_repeat,
                    "training",
                )
            observation, info = env.reset()

        if i >= args.start_training:
            online_batch = (
                next(online_iterator) if online_iterator is not None else None
            )
            offline_batch = (
                next(offline_iterator)
                if offline_iterator is not None
                else None
            )
            batch = combine(offline_batch, online_batch)
            agent, update_info = agent.update(batch, args.utd_ratio)

            if i % args.log_interval == 0:
                log(update_info, i * action_repeat, "training")

        if i % args.eval_interval == 0:
            eval_info = evaluate(
                agent, eval_env, args.eval_episodes, args.save_video
            )
            log(eval_info, i * action_repeat, "evaluation")

            if args.save_dir is not None:
                torch.save(
                    agent.state_dict(),
                    os.path.join(args.save_dir, f"agent_{i * action_repeat}.pt"),
                )


if __name__ == "__main__":
    main()
