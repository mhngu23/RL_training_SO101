# RL_training_SO101

RL fine-tuning of an open-source LLM to control an **SO-101 robot arm** in a **MuJoCo**
simulation, using **[verl](https://github.com/volcengine/verl)** (multi-turn GRPO, FSDP actor, vLLM rollout).

The LLM acts as a high-level controller. Each turn it calls one tool (`move_to(x, y, z)`,
`open_gripper()`, `close_gripper()`), the simulator executes it (top-down IK + a smooth
joint trajectory with real contact physics) and returns the new state as text. The episode
ends when the model replies without a tool call or runs out of actions; the episode's
trajectory is then scored by a reward function, and that score is the GRPO reward.

```
dataset row (task, seed) ──► SO101AgentLoop ──► vLLM generates <tool_call>
                                   ▲                         │
                                   │   observation text      ▼
                                   └──────────── SO101Env (MuJoCo) ──► trajectory ──► reward ──► reward_score
```

The reward is where this repo departs from a fixed RL setup. Besides the hand-written
`baseline`, **Claude writes the reward functions**: an outer loop proposes per-task rewards,
filters them offline, trains short GRPO runs with them, and has Claude diagnose filmed failures to
write better ones (see [LLM-written rewards](#llm-written-rewards)). The task's hand-written
success check stays the referee, so the two kinds of reward are compared on the same metric.

```
              ┌─────────────── outer loop: reward search (scripts/reward_search.py) ───────────────┐
              │  Claude writes rewards ─► offline pre-screen ─► short GRPO runs ─► Claude analyses │
              │        ▲                                                         filmed failures   │
              │        └─────────────────────────── diagnosis ◄───────────────────────────┘        │
              └───────────────────────────────────────┬────────────────────────────────────────────┘
                                                      │ best reward per task (SO101_REWARD=<dir>)
                                                      ▼
              inner loop: GRPO (scripts/train_grpo.sh), unchanged except for the reward
```

**Results so far** ([details](#results-preliminary)): with the same GRPO config, the first
Claude-written reach reward reaches 90% training success at step 7 instead of 11, doubles mean
success over the first 10 steps (0.52 vs 0.26) and averages 0.84 vs 0.74 over all 30 steps. Lift
and place are not learned with the round-1 rewards (0% vs the baseline's 55% / 6% late in the run);
the search is still running rounds 2–3.

## Tasks

| task    | goal                                                    | scripted expert |
|---------|---------------------------------------------------------|-----------------|
| `reach` | gripper 5 cm above the cube (within 2 cm)               | 100%            |
| `lift`  | grasp the cube and raise its centre to z ≥ 5 cm         | ~97%            |
| `place` | put the cube on the green target disc (within 3 cm) and release it | ~97% |

Cube and target are spawned 16–26 cm from the base, inside the arm's top-down workspace.

**Reward** (`SO101Env.reward`) is pluggable, chosen with `SO101_REWARD` (see
[LLM-written rewards](#llm-written-rewards)). The default, `baseline`
(`src/so101_rl/rewards/baseline.py`): `1.0` on success; otherwise shaped partial credit capped at
`0.5` (approach progress, grasp, lift height, distance moved toward target);
`-0.05` per malformed or unknown tool call (up to 4). Whatever the reward, `SO101Env.success()`
is logged unchanged, so runs with different rewards are compared on the same success metric.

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

## LLM-written rewards

Hand-tuned shaping (the `baseline` reward above) may not be the best signal. Instead,
`scripts/reward_search.py` has Claude write the per-task reward functions (Eureka-style). GRPO
then trains with them unchanged; only the reward differs from the baseline run.

```
Claude ──► 4 reward candidates / task ──► offline pre-screen ──► top 2 ──► 30-step GRPO runs
  ▲                                       (expert > partial > random,      (validated on the
  │                                        finite, in [-1, 1.5])            `search` split)
  └── Claude diagnoses keyframes of the best run's failed filmed episodes ◄────────┘
```

### How it works

- **Reward interface.** A reward is a module with `COMPONENTS` and
  `compute_reward(traj) -> (score, {term: value})`. `traj` is `SO101Env.trajectory()`: every tool
  call with the state after it (gripper/cube positions, grasp, IK error, valid/invalid) plus
  episode summaries (schema: `so101_rl.rewards.TRAJECTORY_DOC`). Training picks the reward with
  `SO101_REWARD=baseline` (default) or `SO101_REWARD=<dir>` holding `{reach,lift,place}.py`
  (missing tasks fall back to baseline). The baseline was moved to `rewards/baseline.py` unchanged
  (bit-identical scores).
- **Referee.** `SO101Env.success()` stays hand-written and is logged identically for every reward,
  so runs are compared on success, never on reward value.
- **Safety.** Generated code runs with only `math`/`numpy` and a small builtin set (no file, OS or
  dunder access). If it raises or returns NaN during training, the episode scores 0 and
  `reward_error` is logged instead of the run dying. This guards against mistakes, not attackers.
- **Search loop**, per round and task:
  1. Claude writes 4 candidates (it sees the policy's prompt, the trajectory schema and the
     success rules, not the baseline reward).
  2. Offline pre-screen, free and on CPU: each candidate scores scripted-expert, half-expert and
     random episodes; it must not crash, must stay finite and within [-1, 1.5], and must rank
     expert > partial > random. Survivors are ranked by that margin.
  3. The top 2 are trained for 30 GRPO steps (run *j* trains every task's *j*-th survivor, so 2
     runs cover all tasks) and scored by the area under their success curve on the **`search`**
     split (`make_dataset.py` writes it with its own seed range; selection never touches `val`).
  4. Claude looks at keyframes (one frame after each action) plus the state log of the best
     run's filmed failures and writes `diagnosis.json`; the writer gets it next round.
  After 3 rounds the best per task (ties: fewer terms, then shorter code) is copied to `<out>/best/`.
- **Claude access.** Default `--backend claude-code` runs headless Claude Code (`claude -p`) on
  your Claude Code login, so no API key is needed; keyframes are handed over as PNGs it opens with
  its Read tool (its only tool). `--backend api` uses the Anthropic API with `ANTHROPIC_API_KEY`.
  Both roles default to **Claude Haiku 5.5** (cheap: about $0.01 per task per round); change with
  `--writer-model` / `--analyst-model`.

### Running it

```bash
pip install -e '.[search]'
python scripts/make_dataset.py --out /scratch/$USER/so101_rl/data/so101   # train / val / search splits
```

The baseline (`grpo_qwen2.5-1.5b_1205_1303`) is `train_grpo.sh` defaults plus `ACTOR_LR=2e-6` on one
80 GB H100; the search uses the same settings (`--actor-lr 2e-6` is the default). How it fits on
the hardware differs:

```bash
# One H100 (80 GB): exactly the baseline config. Inside a Slurm job, e.g. as an overlapping step:
srun --jobid <job> --overlap --gres=gpu:<n> \
  python scripts/reward_search.py --out /scratch/$USER/so101_rl/reward_search/<name> \
    --data-dir /scratch/$USER/so101_rl/data/so101 --gpus <id> --gpus-per-run 1 --no-offload --rollout-gpu-mem 0.5

# Two A100s (40 GB each): the defaults. One run at a time, data-parallel over both GPUs, actor
# weights + Adam state offloaded to CPU between phases, vLLM capped at 35% of each GPU.
python scripts/reward_search.py --out /scratch/$USER/so101_rl/reward_search/<name> \
    --data-dir /scratch/$USER/so101_rl/data/so101
```

The A100 settings change where tensors live and how a batch is split, not the GRPO update. With the
baseline's settings a single A100 runs out of memory in the backward pass, and two A100s without
offload fail when vLLM wakes up after the first update. Runs launched from a Slurm step get
`ROCR_VISIBLE_DEVICES` removed, because verl refuses to start when it is set next to
`CUDA_VISIBLE_DEVICES`. The venv's editable install may point at another checkout, so each run is
started with `PYTHONPATH=<this checkout>/src`.

A short run takes about 50 s/step on an H100 and about 90 s/step on two A100s, so a 3-round search is
about 2.5–4 h. Add `--pause-between-rounds` to review (and edit `diagnosis.json`) between rounds,
and pass extra Hydra overrides for the short runs after `--`.

### Outputs

```
<out>/search.log
<out>/round_<r>/<task>/cand_<i>.py, cand_<i>.prescreen.json, diagnosis.json
<out>/round_<r>/run_<j>/reward/{reach,lift,place}.py     # the reward set that run trained with
<out>/round_<r>/run_<j>/train.log, metrics.jsonl          # verl log and file-logger metrics
<out>/round_<r>/run_<j>/train/videos/step_<NNNNN>/{success,fail}/<task>_<seed>.mp4 + .json
<out>/round_<r>/summary.json, <out>/summary.json, <out>/best/{reach,lift,place}.py
```

- **W&B**: each short run is its own run in project `so101_llm_rl`, named
  `rs_<out-name>_round_<r>_run_<j>` (`--no-wandb` to turn off). Selection metric:
  `val-aux/so101_<task>/success/mean@1` (on the search split); reward terms:
  `so101_train/<task>/rc/<term>`; videos: `rollout_videos/<task>_<seed>`.
- **Videos** use the same layout and format as the baseline's
  (`checkpoints/<experiment>/videos/...`): 6 fixed search-split episodes per task, filmed at every
  validation (every 5 steps), sorted into `success/` and `fail/`. The `.json` sidecar also carries
  the per-step trajectory and keyframe indices.

### Comparing with the baseline

Train the frozen winner with the baseline's exact command, changing only the reward, and compare
on the `val` split at the same step budget:

```bash
SO101_REWARD=/scratch/$USER/so101_rl/reward_search/<name>/best EXPERIMENT_NAME=grpo_llmreward_<name> \
  ACTOR_LR=2e-6 bash scripts/train_grpo.sh                          # one H100, like the baseline

# same on two A100s:
#   NGPUS=2 ROLLOUT_GPU_MEM_UTIL=0.35 ... bash scripts/train_grpo.sh \
#     actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
```

Metrics: area under `val-aux/so101_<task>/success/mean@1`, steps to a success threshold, and final
success, mainly on lift and place (reach is solved within ~10 steps either way). Don't compare
`critic/score` or the validation reward: the rewards have different scales.

## Results (preliminary)

**Headline: reach.** It is the only task with a completed comparison so far. One seed per arm,
same `train_grpo.sh` config (`ACTOR_LR=2e-6`, batch 64×8, KL 0.001) and the same training
episodes in the same order. Metric: success rate of each step's training batch
(`so101_train/reach/success`), comparable across runs because both draw from the same train split.

All three runs below completed the full 30 steps.

| reward | hardware | first step ≥ 50% | first step ≥ 90% | mean, steps 1–10 | mean, steps 1–30 | mean, steps 21–30 |
|---|---|---|---|---|---|---|
| hand-written `baseline` (`grpo_qwen2.5-1.5b_1205_1303`) | 1× H100 | 9 | 11 | 0.26 | 0.74 | 1.00 |
| Claude-written, round 1 (`rs_run7_h100_round_1_run_0`) | 1× H100, identical config | **6** | **7** | **0.52** | **0.84** | 0.99 |
| Claude-written, round 1 (`rs_run5_round_1_run_0`) | 2× A100 + offload | 7 | 8 | 0.47 | 0.81 | 0.96 |

Both arms end at ~100% reach; the Claude reward gets there about 4 steps (≈35%) sooner.

Per-step reach success, steps 1–12:

```
baseline       .03 .03 .05 .07 .12 .17 .32 .39 .65 .77 .91 .97
Claude (H100)  .07 .05 .10 .20 .32 .62 .91 .96 .96 .99 1.0 .99
```

Held-out validation agrees: reach is 100% at step 5 for the Claude reward (`search` split) and
at step 10 for the baseline (`val` split, validated every 10 steps). The two splits differ, so
the training-batch numbers above are the like-for-like ones.

The winning reach reward is "success first, with capped penalties for named failure modes"
(invalid calls, IK shortfall, disturbing the cube, needless grasping, long episodes), written by
Claude Haiku 5.5 in its first round with no feedback yet.

**Not (yet) better: lift and place.** With the round-1 rewards neither is learned: 0% training
success at every one of the 30 steps on both runs, against a baseline that reaches 50% lift at
step 18 and averages 55% lift and 6% place over steps 21–30. The lift
reward pays 1.0 only for full success and at most 0.1 for hovering above the cube, with nothing for
grasping or lifting, so the policy learns to hover and stop: it never grasped once. The baseline
pays for grasping and lift height. The pre-screen let it through because it only checks expert >
half-expert > random. A stage check (grasped and lifting > grasped > hovering) would reject such
rewards; the round-1 diagnosis feeds this failure back to the writer for rounds 2–3.

**Caveats.** One seed per arm; round-1 candidates only; runs are short (30 steps); the search
split has 40 reach / 22 lift / 34 place episodes. The real test is training the frozen winners
against the baseline on the `val` split ([Comparing with the baseline](#comparing-with-the-baseline)).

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
src/so101_rl/rewards/        pluggable rewards: baseline, restricted loader for generated code
src/so101_rl/reward_search/  search loop, pre-screen, Claude writer/analyst, GRPO run adapter
scripts/reward_search.py     LLM reward search driver
```

## Extending

- **New task:** add it to `TASKS`, `task_instruction` and `success` in `env.py`, its baseline
  shaping in `rewards/baseline.py`, its success rule in `rewards.TRAJECTORY_DOC`, and its plan in
  `sim/scripted.py` (the reward pre-screen needs expert episodes).
- **New skill/tool:** add a method on `SO101Env`, a schema in `prompts.TOOL_SCHEMAS` and a
  branch in `prompts.execute_tool`.
- **Vision:** `SO101Env.render()` already produces RGB frames. Returning them as
  `ToolResponse(image=...)` from `SO101AgentLoop._call_tool` lets a VLM (e.g. Qwen2.5-VL)
  act from pixels instead of the text state.
