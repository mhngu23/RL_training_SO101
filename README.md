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

## Branches

Each line of work lives on its own branch. All three share the simulator, the tasks and the
training launcher on `main`, and change one thing.

| branch | what changes | status |
|---|---|---|
| [`main`](https://github.com/mhngu23/RL_training_SO101/tree/main) | baseline: text state in, tool calls out, hand-written reward | Qwen2.5-1.5B after 60 GRPO steps: reach 100%, lift 63% on held-out episodes, ahead of zero-shot Claude Opus 5.5 on lift ([benchmark](#benchmark-rl-model-vs-zero-shot-claude), [model](https://huggingface.co/hoang-khora/so101-qwen2.5-1.5b-grpo)) |
| [`llm-reward-search`](https://github.com/mhngu23/RL_training_SO101/tree/llm-reward-search) | **the reward**: Claude writes it | preliminary: reach learned faster than with the hand-written reward; lift and place not learned yet |
| [`vlm`](https://github.com/mhngu23/RL_training_SO101/tree/vlm) | **the input**: the policy also sees camera images | training set up, no results yet |

### `llm-reward-search`: rewards written by Claude

The reward on `main` is hand-tuned shaping. This branch tests whether Claude can write better
per-task rewards, in the style of Eureka. An outer loop (`scripts/reward_search.py`):

1. Claude writes 4 reward candidates per task.
2. A free offline pre-screen rejects candidates that crash, leave their range, or fail to rank
   scripted-expert > half-done > random episodes.
3. The best 2 train short (30-step) GRPO runs with the unchanged `main` launcher.
4. Claude watches keyframes of the failed episodes and writes a diagnosis for the next round.

The hand-written success check stays the referee, so all rewards are compared on success rate,
never on reward value. Claude runs headless through Claude Code (Haiku 5.5 by default, about
$0.01 per task per round), or through the API with a key.

**Preliminary results** (one seed per arm, round 1, same config as the baseline):
- **Reach:** with the Claude-written reward, the policy hits 90% training success at step 7
  instead of step 11, and mean success over steps 1–10 doubles (0.52 vs 0.26).
- **Lift and place:** not learned yet. The round-1 lift reward paid almost nothing for grasping,
  so the policy learned to hover above the cube. The diagnosis feeds this back for rounds 2–3.

See the branch README for how to run it and the full results.

### `vlm`: camera images as input

On `main` the policy reads object positions as text, so a real robot would need a separate
perception system to supply them. On this branch a vision-language model
(`Qwen/Qwen3-VL-2B-Instruct`) also gets a 320×256 camera frame (about 80 image tokens), both in
the opening prompt and after every action, alongside the same text state. Run it with
`scripts/train_grpo_vlm.sh`. The image-only variant (pixels, no coordinates) is the next step
and is described in that branch's README.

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

## Benchmark: RL model vs zero-shot Claude

Our RL-trained 1.5B model against Claude Haiku 5.5 and Claude Opus 5.5 used zero-shot through
Claude Code. All three get the same 60 held-out episodes (30 reach, 30 lift, validation seeds
never seen in training), the same system prompt, the same three tools and the same 20-action
budget.

| model | reach | lift | TTFB p50 | first token p50 | turn p50 | time / episode | input tokens / episode (cached) | output tokens / episode | cost / episode |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-1.5B + GRPO, step 60** (ours) | 100% | **63%** | **0.02 s** | **0.02 s** | **0.14 s** | **1.9 s** | 16.2k (–) | **575** | local GPU |
| Claude Opus 5.5, zero-shot | 100% | 27% | 0.83 s | 1.20 s | 2.72 s | 18.4 s | 20.5k (16.8k) | 1,707 | $0.067 |
| Claude Haiku 5.5, zero-shot | 100% | 3% | 0.70 s | 0.84 s | 1.44 s | 11.7 s | 26.2k (22.5k) | 1,681 | $0.002 |

- **Success:** reach is solved by every model. On lift, 60 GRPO steps take the 1.5B model to
  2.3× Opus 5.5 and 20× Haiku 5.5 zero-shot.
- **Latency:** the RL model starts answering in 20 ms and finishes an episode in about 2 s;
  Claude takes 12–18 s. Most of Claude's time is thinking (default effort). Our model runs on a
  local H100 with no network hop, so part of the gap is infrastructure.
- **Tokens:** the RL model generates about 3× fewer output tokens per episode, with no thinking.
- The place task is left out of this table. Its success check is being tightened: it currently
  accepts a cube pressed onto the target in a closed gripper, and the RL policy exploits that.

How it was measured (`scripts/benchmark_models.py`):
- **Claude:** runs headless through Claude Code (`claude -p`) on the logged-in account. Claude
  Code's system prompt is replaced with ours, its built-in tools are disabled, and the sim
  tools come from an MCP server (`scripts/so101_mcp_server.py`).
- **Our model:** served by vLLM on one H100; its `<tool_call>` text is parsed exactly as in
  training.
- **Settings:** 4 episodes run concurrently for every model.
- **Metrics:**
  - TTFB: request sent to first streamed byte.
  - First token: first generated token, which for Claude can be hidden thinking.
  - Turn: one full assistant response.
  - Cost: Claude Code's reported cost.

```bash
pip install -e '.[bench]'
python scripts/benchmark_models.py --backend claude-code --model claude-opus-5-5 --out outputs/bench
vllm serve <merged_ckpt> --served-model-name so101 --port 8000 &
python scripts/benchmark_models.py --backend openai --base-url http://localhost:8000/v1 \
    --model so101 --label qwen2.5-1.5b-grpo --out outputs/bench
python scripts/benchmark_models.py --report outputs/bench   # writes outputs/bench/comparison.md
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
scripts/benchmark_models.py  success / latency / token comparison (vLLM model or Claude Code)
scripts/so101_mcp_server.py  one sim episode as MCP tools, for Claude Code
src/so101_rl/sim/env.py      MuJoCo scene, IK, skills, success + reward
src/so101_rl/sim/scripted.py scripted expert
src/so101_rl/prompts.py      system prompt, tool schemas, tool dispatch
src/so101_rl/agent_loop.py   verl ToolAgentLoop subclass that owns one env per trajectory
```

## Extending

- **New task:** add it to `TASKS`, `task_instruction`, `success` and `reward` in `env.py`.
- **New skill/tool:** add a method on `SO101Env`, a schema in `prompts.TOOL_SCHEMAS` and a
  branch in `prompts.execute_tool`.
- **Vision:** `SO101Env.render()` already produces RGB frames. Returning them as
  `ToolResponse(image=...)` from `SO101AgentLoop._call_tool` lets a VLM (e.g. Qwen2.5-VL)
  act from pixels instead of the text state.
