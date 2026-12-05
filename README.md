# RL_training_SO101

We teach a small language model (Qwen2.5-1.5B) to control a simulated **SO-101 robot arm** with
reinforcement learning, and we let **Claude write the reward functions** instead of hand-writing them.

- **The robot.** The model never moves joints directly. Each turn it calls a tool:
  `move_to(x, y, z)`, `open_gripper()` or `close_gripper()`. The MuJoCo simulator carries the call
  out and replies with the new state as text (where the gripper and cube are, whether the cube is held).
- **The learning.** After each episode a *reward function* scores what happened, and
  [verl](https://github.com/volcengine/verl)'s GRPO updates the model to make high-scoring
  behaviour more likely.
- **The question.** Hand-written rewards are guesswork. Can an LLM write rewards that make the
  robot learn faster? A separate, hand-written *success check* decides whether a task was actually
  done, so every reward is judged on the same scoreboard.

```
                    ┌───────── reward search (scripts/reward_search.py) ─────────┐
                    │                                                            │
                    │   Claude writes      quick offline     short training      │
                    │   reward code   ──►  sanity check  ──► runs (30 steps) ──┐ │
                    │       ▲                                                  │ │
                    │       └──── Claude watches failed episodes and explains ◄┘ │
                    └──────────────────────────────┬─────────────────────────────┘
                                                   │ best reward per task
                                                   ▼
   robot task ──► model calls a tool ──► simulator ──► reward ──► GRPO update   (scripts/train_grpo.sh)
```

## Results so far (preliminary)

**Reach: the Claude-written reward learns about 35% faster.** Both runs use the same model, the
same training settings and the same training episodes in the same order. Only the reward differs.

| reward | step at which ≥ 90% of episodes succeed | average success, first 10 steps | average success, all 30 steps |
|---|---|---|---|
| hand-written (baseline) | 11 | 26% | 74% |
| **written by Claude** | **7** | **52%** | **84%** |

Success rate of each training step's episodes, steps 1–12:

```
hand-written   3%  3%  5%  7% 12% 17% 32% 39% 65% 77% 91% 97%
Claude         7%  5% 10% 20% 32% 62% 91% 96% 96% 99% 100% 99%
```

A second run with the same Claude reward on different GPUs (2× A100) gave nearly the same result:
90% at step 8, 47% average over the first 10 steps.

**Lift and place: not better yet.** With Claude's first-round rewards the robot never learned to
pick up the cube (0% on every step), while the hand-written reward reached 55% on lift. The reason
is visible in the code Claude wrote: it paid for full success and for hovering above the cube, but
nothing for grabbing or raising it, so the robot learned to hover and stop. The search keeps
going: Claude is shown these failures and writes new rewards in rounds 2 and 3.

**How much to trust this.** One training run per reward, short runs (30 steps), and only Claude's
first attempt with no feedback yet. The real test, still to do, is training the final rewards
against the baseline on held-out episodes ([how](#compare-with-the-baseline)).

<details><summary>Run names and exact setup</summary>

- Baseline: W&B run `grpo_qwen2.5-1.5b_1205_1303`, 1× H100, `train_grpo.sh` defaults plus
  `ACTOR_LR=2e-6` (batch 64 prompts × 8 samples, KL 0.001).
- Claude reward: `rs_run7_h100_round_1_run_0`, same hardware and config; and
  `rs_run5_round_1_run_0` on 2× A100 (memory settings in [Hardware](#hardware-notes)).
- Metric: `so101_train/<task>/success`, the success rate of each step's training batch. Both arms
  draw training episodes from the same split, so this is the like-for-like comparison. Held-out
  validation agrees for reach (100% at step 5 for Claude's reward, by step 10 for the baseline),
  but the two runs validate on different held-out sets, so it is not directly comparable.
- The winning reach reward: "success first, with capped penalties for named failure modes"
  (invalid calls, arm can't reach the target, disturbing the cube, needless grasping, long
  episodes), written by Claude Haiku 5.5.
</details>

## Quick start

```bash
# 1. environment (venv on /scratch) and tests
bash scripts/setup_env.sh
source /scratch/$USER/venvs/so101_verl/bin/activate
pip install -e '.[search]'
pytest

# 2. episodes: train / val (held out, for results) / search (held out, for choosing rewards)
python scripts/make_dataset.py --out /scratch/$USER/so101_rl/data/so101

# 3a. train with the hand-written reward (the baseline)
DATA_DIR=/scratch/$USER/so101_rl/data/so101 ACTOR_LR=2e-6 bash scripts/train_grpo.sh

# 3b. or let Claude search for better rewards (2–4 h; see Hardware notes for H100 vs A100)
python scripts/reward_search.py --out /scratch/$USER/so101_rl/reward_search/<name> \
    --data-dir /scratch/$USER/so101_rl/data/so101

# 4. train with the rewards Claude found
SO101_REWARD=/scratch/$USER/so101_rl/reward_search/<name>/best \
  DATA_DIR=/scratch/$USER/so101_rl/data/so101 ACTOR_LR=2e-6 bash scripts/train_grpo.sh
```

The reward search calls Claude through **Claude Code** (`claude -p`, your existing login, no API
key needed) and uses the cheap **Claude Haiku 5.5** model, about $0.01 per task per round.

## How it works

### The tasks

| task    | goal                                                          | scripted solution succeeds |
|---------|---------------------------------------------------------------|----------------------------|
| `reach` | put the gripper 5 cm above the cube (within 2 cm)             | 100% |
| `lift`  | grab the cube and raise its centre to at least 5 cm           | ~97% |
| `place` | put the cube on the green target disc (within 3 cm) and let go | ~97% |

The cube and target appear 16–26 cm from the robot's base. An episode ends when the model answers
without calling a tool, or after 20 actions.

### Rewards

A reward is a small Python file with one function: it receives the whole episode (every tool call
and the state after it) and returns a score plus named parts of that score, which are logged.

```python
COMPONENTS = ("approach", "grasp")           # names of the logged parts
def compute_reward(traj):                    # traj = SO101Env.trajectory()
    ...
    return score, {"approach": a, "grasp": g}
```

- `SO101_REWARD` picks the reward for training: `baseline` (default, the hand-written one in
  `src/so101_rl/rewards/baseline.py`) or a folder with `reach.py`, `lift.py`, `place.py`. Tasks
  without a file use the baseline.
- The baseline pays 1.0 for success, otherwise up to 0.5 for progress (getting close, grabbing,
  lifting, moving toward the target), minus 0.05 per malformed tool call.
- Success is always decided by `SO101Env.success()`, which is logged the same way whatever the
  reward. Compare runs on success, never on reward values (different rewards use different scales).
- Code written by Claude may only use `math` and `numpy`, with no file or system access. If it
  crashes during training, that episode scores 0 and `reward_error` is logged; training continues.

### The reward search

Each round, for each task:

1. **Write.** Claude gets the robot's instructions, the episode format and the success rules
   (not the hand-written reward) and writes 4 different reward functions.
2. **Sanity check (free, no GPU).** Each candidate scores three kinds of recorded episodes:
   a scripted expert that succeeds, the same expert stopped halfway, and random actions. It must
   not crash, must stay within [-1, 1.5], and must score expert > halfway > random.
3. **Try out.** The 2 best candidates are each trained for 30 steps. Each one is scored by how
   quickly success rises on the `search` episodes, a held-out set used only for this choice, so
   the final results on `val` stay unbiased.
4. **Explain.** Claude looks at camera frames (one after each action) and the state log of
   episodes that failed, and writes a diagnosis such as "never closes the gripper on the cube".
   The next round's writer sees it.

After 3 rounds the best reward per task is copied to `<out>/best/`.
`--pause-between-rounds` stops after each round so you can read (and edit) the diagnoses.

### Compare with the baseline

Train the final rewards with the baseline's exact command, changing only `SO101_REWARD` (step 4
of the quick start), then compare `val-aux/so101_<task>/success/mean@1`: how fast it rises, the
step at which it crosses a threshold, and where it ends, mainly for lift and place.

## Hardware notes

The baseline was trained on one **80 GB H100**. The same settings do not fit on a **40 GB A100**,
so the search has two modes. Neither changes what the training computes, only where memory goes.

```bash
# One H100: exactly the baseline's settings.
python scripts/reward_search.py ... --gpus <id> --gpus-per-run 1 --no-offload --rollout-gpu-mem 0.5

# Two A100s (the default): each run uses both GPUs, keeps model weights and optimizer state in
# CPU memory between phases, and gives the text generator (vLLM) 35% of each GPU instead of 50%.
python scripts/reward_search.py ...
```

<details><summary>Why, and other details</summary>

- On one A100 the training step runs out of memory. On two A100s without offloading, vLLM
  cannot get its memory back after the first update. To train the final reward on A100s, add
  `NGPUS=2 ROLLOUT_GPU_MEM_UTIL=0.35` and
  `actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True`.
- Inside a Slurm job (e.g. `srun --jobid <job> --overlap`), `ROCR_VISIBLE_DEVICES` is removed from
  each run because verl refuses to start when it is set.
- Each run is started with `PYTHONPATH=<this checkout>/src`, so it uses this checkout's code even if
  the venv's editable install points elsewhere.
- Speed: about 50 s per step on an H100, 90 s on two A100s. A 3-round search takes 2.5–4 h.
- Extra verl (Hydra) settings for the short runs can be passed after `--`.
- **Why verl 0.8.0?** The cluster's NVIDIA driver supports CUDA ≤ 12.7; verl ≥ 0.9 needs CUDA 13
  builds of torch/vLLM. With driver ≥ 580, bump `verl` in `pyproject.toml`.
</details>

## Monitoring and outputs

Everything logs to Weights & Biases, project `so101_llm_rl` (`WANDB_ENTITY=...` to change the
entity, `LOGGER='["console"]'` or `--no-wandb` to turn it off).

| W&B key | meaning |
|---|---|
| `so101_train/<task>/success` | success rate of this step's training episodes |
| `val-aux/so101_<task>/success/mean@1` | success on held-out episodes (`val`, or `search` during the reward search) |
| `so101_train/<task>/rc/<part>` | the named parts of a Claude-written reward |
| `so101_train/<task>/ever_grasped`, `num_actions`, `num_invalid` | behaviour |
| `rollout_videos/<task>_<seed>` | video of a fixed held-out episode, with outcome and action list |
| `critic/score/mean` | mean reward (not comparable across different rewards) |

**Videos.** At every validation a fixed set of held-out episodes is filmed (2 per task in normal
training, 6 per task in the reward search) and saved as
`<run dir>/videos/step_<N>/{success,fail}/<task>_<seed>.mp4`, with a `.json` file holding the
outcome and the actions.

**Reward-search folder** (`--out`):

```
search.log
round_<r>/<task>/cand_<i>.py                 the rewards Claude wrote
round_<r>/<task>/cand_<i>.prescreen.json     sanity-check result
round_<r>/<task>/diagnosis.json              Claude's explanation of the failures
round_<r>/run_<j>/reward/                    the rewards that run trained with
round_<r>/run_<j>/train.log, metrics.jsonl   training log and metrics
round_<r>/run_<j>/train/videos/...           filmed episodes
best/{reach,lift,place}.py                   the winners
summary.json
```

Each short run is its own W&B run named `rs_<out-folder>_round_<r>_run_<j>`.

## Other tools

```bash
# success rates of the scripted expert, the untrained model, or a trained checkpoint
python scripts/evaluate.py --policy scripted --episodes 30
python scripts/evaluate.py --model Qwen/Qwen2.5-1.5B-Instruct
python scripts/evaluate.py --model <merged_ckpt> --videos 2 --out outputs/eval

# turn a training checkpoint into a normal Hugging Face model first
python -m verl.model_merger merge --backend fsdp \
  --local_dir /scratch/$USER/so101_rl/checkpoints/<exp>/global_step_N/actor \
  --target_dir /scratch/$USER/so101_rl/merged/<exp>_stepN

# curriculum: easier tasks first
python scripts/make_dataset.py --out data/stage1 --tasks reach,lift
python scripts/make_dataset.py --out data/stage2 --tasks reach,lift,place --weights 1,2,4
```

`scripts/train_grpo.sh` reads its settings from environment variables at the top of the file
(`MODEL_PATH`, `NGPUS`, `ACTOR_LR`, ...); extra arguments go to verl, e.g.
`bash scripts/train_grpo.sh trainer.total_epochs=5`. Checkpoints go to
`/scratch/$USER/so101_rl/checkpoints/<experiment>`.

## Code layout

```
src/so101_rl/sim/env.py        simulator: scene, arm control, success check, episode log
src/so101_rl/sim/scripted.py   scripted expert
src/so101_rl/prompts.py        what the model is told, tool definitions
src/so101_rl/agent_loop.py     connects verl's multi-turn rollout to the simulator
src/so101_rl/rewards/          hand-written baseline + safe loader for Claude-written rewards
src/so101_rl/reward_search/    the search loop, sanity check, Claude calls, short training runs
src/so101_rl/train.py          verl entry point + extra metrics and videos
src/so101_rl/media.py          episode videos
scripts/train_grpo.sh          training launcher
scripts/reward_search.py       reward search launcher
scripts/make_dataset.py        episode lists (train / val / search)
scripts/evaluate.py            evaluation
scripts/setup_env.sh           environment setup
configs/agent_loop.yaml        registers the agent loop with verl
```

**Adding a task:** add it to `TASKS`, `task_instruction` and `success` in `env.py`, a baseline
reward in `rewards/baseline.py`, its success rule in `rewards.TRAJECTORY_DOC`, and a scripted
solution in `sim/scripted.py` (the sanity check needs one).
**Adding a tool:** a method on `SO101Env`, a schema in `prompts.TOOL_SCHEMAS`, a branch in
`prompts.execute_tool`.
