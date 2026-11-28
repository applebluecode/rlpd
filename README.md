# RLPD (PyTorch + Gymnasium + Minari)

PyTorch port of the JAX/Flax RLPD reference implementation.

D4RL has been split into modern Farama packages:

- online environments: **Gymnasium**, **Gymnasium-Robotics**, **MiniGrid**
- offline datasets: **Minari**

This project follows that split.

## Install

```bash
uv sync
# Optional MuJoCo environments
uv sync --extra mujoco
# Optional AntMaze / Adroit / PointMaze environments
uv sync --extra robotics
# Optional MiniGrid environments
uv sync --extra minigrid
# Optional logging
uv sync --extra logging
```

## State-based training

Pure online SAC on a Gymnasium environment:

```bash
python scripts/train_finetuning.py \
  --env_name Pendulum-v1 \
  --config configs/sac_config.py \
  --dataset none \
  --offline_ratio 0.0
```

RLPD with a Minari offline dataset:

```bash
python scripts/train_finetuning.py \
  --env_name HalfCheetah-v5 \
  --dataset minari \
  --dataset_id mujoco/halfcheetah/expert-v0 \
  --config configs/rlpd_config.py \
  --offline_ratio 0.5 \
  --utd_ratio 20
```

If `--dataset_id` is omitted, a default Minari dataset is inferred for common
MuJoCo / AntMaze / PointMaze / Adroit / MiniGrid environment ids.

By default the environment is recovered from the Minari dataset metadata with
`MinariDataset.recover_environment()`, ensuring that the online environment and
offline dataset use the same observation/action spaces. Disable this with
`--no-use_dataset_env` and provide `--env_name` explicitly.

AntMaze example:

```bash
python scripts/train_finetuning.py \
  --env_name AntMaze_UMaze-v5 \
  --dataset minari \
  --dataset_id D4RL/antmaze/umaze-v2 \
  --config configs/rlpd_config.py
```

Adroit example:

```bash
python scripts/train_finetuning.py \
  --env_name AdroitHandPen-v1 \
  --dataset minari \
  --dataset_id D4RL/pen/expert-v2 \
  --config configs/rlpd_config.py
```

## Pixel training

The V-D4RL loader is kept for pixel data:

```bash
python scripts/train_finetuning_pixels.py \
  --env_name cheetah-run-v0 \
  --config configs/rlpd_pixels_config.py \
  --dataset vd4rl \
  --offline_ratio 0.5
```

Pixel environments must support `render_mode="rgb_array"`.

## Data locations

- Minari cache: `~/.minari` by default, or set `MINARI_DATASETS_PATH`
  (also available as `--minari_path`)
- V-D4RL data: `~/.vd4rl/main/<env_name>/<level>/64px`
- Logs/checkpoints: `logs/` (state) and `logs/pixels/` (pixels)

## Notes

- SAC/DrQ in this repository use continuous `Box` action spaces.
  MiniGrid environments have `Discrete` actions and need a discrete-action
  algorithm (or a custom policy/learner); they are registered by
  `register_optional_envs()` but are not directly trainable with
  `SACLearner`/`DrQLearner`.
- Minari downloads are cached under `~/.minari` by default. In environments
  where Hugging Face is unavailable, set a compatible mirror via
  `HF_ENDPOINT` and/or point `MINARI_DATASETS_PATH` at an existing local cache.
