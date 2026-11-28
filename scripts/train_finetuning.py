#!/usr/bin/env python
"""Online + offline SAC/RLPD training with gymnasium environments."""

from __future__ import annotations

import argparse
import os
import pickle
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
from rlpd.data import MinariDataset, ReplayBuffer  # noqa: E402
from rlpd.evaluation import evaluate  # noqa: E402
from rlpd.utils import (  # noqa: E402
    combine,
    default_minari_dataset_id,
    flatten_info,
    load_config,
    record_episode_statistics,
    register_optional_envs,
)
from rlpd.wrappers import wrap_gym  # noqa: E402


def make_env(env_name: str) -> gym.Env:
    register_optional_envs(env_name)
    env = gym.make(env_name)
    return wrap_gym(env)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_name", default="rlpd")
    parser.add_argument("--env_name", default="Pendulum-v1")
    parser.add_argument(
        "--config", default="configs/rlpd_config.py", type=str
    )
    parser.add_argument(
        "--dataset",
        default="none",
        choices=("none", "minari"),
        help="Offline dataset backend (Minari).",
    )
    parser.add_argument(
        "--dataset_id",
        default=None,
        help="Minari dataset id, e.g. mujoco/halfcheetah/expert-v0.",
    )
    parser.add_argument(
        "--dataset_download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download the Minari dataset if it is not cached.",
    )
    parser.add_argument(
        "--minari_path",
        default=None,
        help="Optional MINARI_DATASETS_PATH cache directory.",
    )
    parser.add_argument(
        "--use_dataset_env",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When using Minari, recover the environment used to create the dataset.",
    )
    parser.add_argument("--offline_ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--log_interval", type=int, default=1000)
    parser.add_argument("--eval_interval", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_steps", type=int, default=1_000_000)
    parser.add_argument("--start_training", type=int, default=10_000)
    parser.add_argument("--pretrain_steps", type=int, default=0)
    parser.add_argument("--buffer_size", type=int, default=None)
    parser.add_argument("--utd_ratio", type=int, default=1)
    parser.add_argument("--tqdm", action="store_true")
    parser.add_argument("--save_video", action="store_true")
    parser.add_argument("--checkpoint_model", action="store_true")
    parser.add_argument("--checkpoint_buffer", action="store_true")
    parser.add_argument("--log_dir", default="logs")
    parser.add_argument("--device", default=None)
    parser.add_argument("--use_wandb", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    model_cls = config.pop("model_cls", "SACLearner")
    agent_cls = getattr(agents, model_cls)

    if args.dataset == "none" and args.offline_ratio > 0:
        print("No offline dataset requested; setting offline_ratio=0.")
        args.offline_ratio = 0.0
    if args.dataset != "none" and not (0.0 <= args.offline_ratio <= 1.0):
        raise ValueError("offline_ratio must be in [0, 1].")

    if args.minari_path is not None:
        os.environ["MINARI_DATASETS_PATH"] = os.path.expanduser(
            args.minari_path
        )

    raw_minari_dataset = None
    if args.dataset == "minari":
        if args.dataset_id is None:
            args.dataset_id = default_minari_dataset_id(args.env_name)
            print(f"Using inferred Minari dataset: {args.dataset_id}")
        import minari

        raw_minari_dataset = minari.load_dataset(
            args.dataset_id, download=args.dataset_download
        )
        if args.use_dataset_env:
            register_optional_envs()
            env = wrap_gym(raw_minari_dataset.recover_environment())
        else:
            env = make_env(args.env_name)
    else:
        env = make_env(args.env_name)

    env = record_episode_statistics(env, 1)
    env.reset(seed=args.seed)
    env.action_space.seed(args.seed)

    if raw_minari_dataset is not None and args.use_dataset_env:
        eval_env = wrap_gym(
            raw_minari_dataset.recover_environment(eval_env=True)
        )
    else:
        eval_env = make_env(args.env_name)
    eval_env.reset(seed=args.seed + 42)

    ds = None
    if raw_minari_dataset is not None:
        ds = MinariDataset(
            args.dataset_id,
            download=args.dataset_download,
            observation_space=env.observation_space,
            minari_dataset=raw_minari_dataset,
        )

    replay_buffer = ReplayBuffer(
        env.observation_space,
        env.action_space,
        args.buffer_size or args.max_steps,
    )
    replay_buffer.seed(args.seed)

    agent = agent_cls.create(
        args.seed,
        env.observation_space,
        env.action_space,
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
            wandb_run.log({f"{prefix}/{key}": value for key, value in metrics.items()}, step=step)

    exp_dir = os.path.join(args.log_dir, f"s{args.seed}_{args.pretrain_steps}pretrain")
    if args.checkpoint_model or args.checkpoint_buffer:
        os.makedirs(exp_dir, exist_ok=True)
    chkpt_dir = os.path.join(exp_dir, "checkpoints")
    if args.checkpoint_model:
        os.makedirs(chkpt_dir, exist_ok=True)

    # Offline-only pretraining.
    if ds is not None:
        for i in tqdm(
            range(args.pretrain_steps),
            smoothing=0.1,
            disable=not args.tqdm,
        ):
            batch = ds.sample(args.batch_size * args.utd_ratio)
            if "antmaze" in args.env_name:
                batch["rewards"] = batch["rewards"] - 1.0
            agent, update_info = agent.update(batch, args.utd_ratio)
            if i % args.log_interval == 0:
                log(update_info, i, "offline-training")
            if i % args.eval_interval == 0:
                eval_info = evaluate(
                    agent, eval_env, args.eval_episodes, args.save_video
                )
                log(eval_info, i, "offline-evaluation")

    observation, info = env.reset(seed=args.seed)
    for i in tqdm(
        range(args.max_steps + 1),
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
                    i + args.pretrain_steps,
                    "training",
                )
            observation, info = env.reset()

        if i >= args.start_training:
            total_batch = int(args.batch_size * args.utd_ratio)
            online_batch = None
            offline_batch = None

            if args.offline_ratio < 1.0:
                online_size = int(total_batch * (1.0 - args.offline_ratio))
                online_batch = replay_buffer.sample(online_size)
            if args.offline_ratio > 0.0:
                offline_size = total_batch - (
                    int(total_batch * (1.0 - args.offline_ratio))
                )
                if ds is None:
                    raise RuntimeError("offline_ratio > 0 but no dataset was loaded.")
                offline_batch = ds.sample(offline_size)

            batch = combine(offline_batch, online_batch)
            if "antmaze" in args.env_name:
                batch["rewards"] = batch["rewards"] - 1.0
            agent, update_info = agent.update(batch, args.utd_ratio)

            if i % args.log_interval == 0:
                log(update_info, i + args.pretrain_steps, "training")

        if i % args.eval_interval == 0:
            eval_info = evaluate(
                agent, eval_env, args.eval_episodes, args.save_video
            )
            log(eval_info, i + args.pretrain_steps, "evaluation")

            if args.checkpoint_model:
                torch.save(
                    agent.state_dict(),
                    os.path.join(chkpt_dir, f"agent_{i + args.pretrain_steps}.pt"),
                )
            if args.checkpoint_buffer:
                with open(os.path.join(exp_dir, "buffer.pkl"), "wb") as file:
                    pickle.dump(replay_buffer, file, pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()
