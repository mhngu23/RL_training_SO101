# RL_training_SO101

RL fine-tuning of an open-source LLM to control an **SO-101 robot arm** in a **MuJoCo**
simulation, using **[verl](https://github.com/volcengine/verl)** (multi-turn GRPO, FSDP actor, vLLM rollout).

The LLM acts as a high-level controller. Each turn it calls one tool (`move_to(x, y, z)`,
`open_gripper()`, `close_gripper()`), the simulator executes it (top-down IK + a smooth
joint trajectory with real contact physics) and returns the new state as text. The episode
ends when the model replies without a tool call or runs out of actions; the simulator then
scores the trajectory and that score is the GRPO reward.

```
dataset row (task, seed) ──► SO101AgentLoop ──► vLLM generates <tool_call>
                                   ▲                         │
                                   │   observation text      ▼
                                   └──────────── SO101Env (MuJoCo) ──► final reward_score
```

## Tasks

| task    | goal                                                    | scripted expert |
|---------|---------------------------------------------------------|-----------------|
| `reach` | gripper 5 cm above the cube (within 2 cm)               | 100%            |
| `lift`  | grasp the cube and raise its centre to z ≥ 5 cm         | ~97%            |
| `place` | put the cube on the green target disc (within 3 cm) and release it | ~97% |

Cube and target are spawned 16–26 cm from the base, inside the arm's top-down workspace.

**Reward** (`SO101Env.reward`): `1.0` on success; otherwise shaped partial credit capped at
`0.5` (approach progress, grasp, lift height, distance moved toward target);
`-0.05` per malformed or unknown tool call (up to 4).

## Setup

```bash
bash scripts/setup_env.sh                 # venv on /scratch (override with SO101_VENV=...)
source /scratch/$USER/venvs/so101_verl/bin/activate
pytest                                    # sim + scripted-expert tests, CPU only
```

`setup_env.sh` installs this package plus the pinned training stack and fetches the SO-101
MJCF from MuJoCo Menagerie into `assets/` (git-ignored).

**Why verl 0.8.0?** The cluster's NVIDIA driver supports CUDA ≤ 12.7. verl ≥ 0.9 pins
torch/vLLM builds that only ship for CUDA 13, so 0.8.0 (torch 2.9 + vLLM 0.12, CUDA 12.8)
is the newest release that runs here. If the driver is upgraded to ≥ 580, bump `verl` in
`pyproject.toml`. The agent loop overrides only `ToolAgentLoop.run` / `_call_tool` and sets
`reward_score`; those hooks look the same in 0.10, but this repo has only been tested on 0.8.0.

## Train

```bash
python scripts/make_dataset.py --out data/so101          # 4096 train / 128 val episodes
bash scripts/train_grpo.sh                               # Qwen2.5-1.5B-Instruct, 1 GPU
```

Everything is configurable via env vars at the top of `scripts/train_grpo.sh`, and any
extra arguments are passed to verl as Hydra overrides:

```bash
MODEL_PATH=Qwen/Qwen2.5-3B-Instruct NGPUS=2 LOGGER='["console","wandb"]' \
  bash scripts/train_grpo.sh trainer.total_epochs=5
```

Checkpoints go to `/scratch/$USER/so101_rl/checkpoints/<experiment>`.

### Monitoring (Weights & Biases)

Runs log to W&B by default (project `so101_llm_rl`, your default entity; set
`WANDB_ENTITY=...` to change it, or `LOGGER='["console"]'` to turn it off). The launcher uses
`python -m so101_rl.train`, a thin wrapper over `verl.trainer.main_ppo` that also logs
simulator outcomes for every **training** batch (verl itself only logs them for validation).

| W&B key | meaning |
|---|---|
| `so101_train/success` | success rate of this step's training rollouts (all tasks) |
| `so101_train/<task>/success` | same, per task (`reach`, `lift`, `place`) |
| `so101_train/<task>/ever_grasped`, `.../num_actions`, `.../num_invalid` | behaviour diagnostics |
| `val-aux/so101_<task>/success/mean@1` | greedy success rate on the held-out validation episodes |
| `val-core/so101_<task>/reward/mean@1` | validation reward |
| `critic/score/mean` | mean training reward |
| `num_turns/mean`, `response_length/mean` | episode length in turns / tokens |

| `rollout_videos/<task>_<seed>` | rendered video of a fixed validation episode (2 per task), captioned with outcome, score and the action sequence |

Validation runs before training and every `TEST_FREQ` steps. The same validation episodes are
filmed every time, so you can scrub the W&B media slider to watch one episode improve over
training. Videos are also kept on disk under `$OUTPUT_DIR/videos/step_<N>/{success,fail}/`
(`scripts/evaluate.py --videos` uses the same split under `<out>/videos/`). Change how many
episodes are filmed with `make_dataset.py --val-videos-per-task`.

Curriculum: start with easier tasks, then mix in harder ones, e.g.

```bash
python scripts/make_dataset.py --out data/stage1 --tasks reach,lift
python scripts/make_dataset.py --out data/stage2 --tasks reach,lift,place --weights 1,2,4
```

### Vision (image + text) variant

`scripts/train_grpo_vlm.sh` trains a VLM (default `Qwen/Qwen3-VL-2B-Instruct`) that gets a
320x256 frame from the `obs` camera (80 image tokens) in the opening prompt and after every
action, alongside the same text state. It builds `data/so101_vlm` with
`make_dataset.py --vision` and uses the `so101_vlm_agent` loop (`configs/agent_loop_vlm.yaml`,
`src/so101_rl/vlm_agent_loop.py`). Frames are rendered on one dedicated thread per process
(`src/so101_rl/vision.py`), because EGL contexts are bound to the thread that created them.
Needs `qwen-vl-utils` (part of the `train` extra).

```bash
EXPERIMENT_NAME=grpo_qwen3vl-2b bash scripts/train_grpo_vlm.sh
```

## Evaluate

```bash
python scripts/evaluate.py --policy scripted --episodes 30           # expert upper bound
python scripts/evaluate.py --model Qwen/Qwen2.5-1.5B-Instruct        # zero-shot baseline
python scripts/evaluate.py --model <merged_ckpt> --videos 2 --out outputs/eval
```

To evaluate an RL checkpoint, first merge the FSDP shards into a Hugging Face model:

```bash
python -m verl.model_merger merge --backend fsdp \
  --local_dir /scratch/$USER/so101_rl/checkpoints/<exp>/global_step_N/actor \
  --target_dir /scratch/$USER/so101_rl/merged/<exp>_stepN
```

## Layout

```
configs/agent_loop.yaml      registers the so101_agent loop with verl
scripts/setup_env.sh         venv + deps + assets
scripts/make_dataset.py      parquet of (task, seed) episodes with opening prompts
scripts/train_grpo.sh        verl GRPO launcher
src/so101_rl/train.py        verl entrypoint + per-task success metrics + W&B rollout videos
src/so101_rl/media.py        episode video writer
scripts/evaluate.py          batched vLLM / scripted rollouts, success table, videos
src/so101_rl/sim/env.py      MuJoCo scene, IK, skills, success + reward
src/so101_rl/sim/scripted.py scripted expert
src/so101_rl/prompts.py      system prompt, tool schemas, tool dispatch
src/so101_rl/agent_loop.py   verl ToolAgentLoop subclass that owns one env per trajectory
```

## Extending

- **New task:** add it to `TASKS`, `task_instruction`, `success` and `reward` in `env.py`.
- **New skill/tool:** add a method on `SO101Env`, a schema in `prompts.TOOL_SCHEMAS` and a
  branch in `prompts.execute_tool`.
- **Vision only:** override `_initial_messages` / `_observation` in `SO101VLMAgentLoop` to
  drop the text state and act from pixels alone.
