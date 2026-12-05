#!/usr/bin/env bash
# Multi-turn GRPO on the SO-101 MuJoCo tasks with verl (FSDP actor + vLLM rollout).
#
#   bash scripts/train_grpo.sh                       # defaults below
#   MODEL_PATH=Qwen/Qwen2.5-3B-Instruct NGPUS=4 bash scripts/train_grpo.sh
#   bash scripts/train_grpo.sh trainer.total_epochs=5   # extra Hydra overrides pass through
#
# Every knob is an env var; anything else can be appended as a Hydra override.
#
# Training is open-ended by default (TOTAL_EPOCHS is effectively unbounded): it keeps
# learning until you stop it. Re-running with the same EXPERIMENT_NAME resumes from the
# latest checkpoint and continues the same W&B run.
set -xeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

# ---- user-adjustable ----
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}
DATA_DIR=${DATA_DIR:-$REPO_DIR/data/so101}
NGPUS=${NGPUS:-1}
NNODES=${NNODES:-1}

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}       # episodes (prompts) per step
ROLLOUT_N=${ROLLOUT_N:-8}                      # GRPO group size: rollouts per episode
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-5120}  # all turns (actions + observations) of one episode
MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU:-16384}  # >= prompt + response (dynamic batching)
MAX_TURNS=${MAX_TURNS:-21}                     # >= max_actions (make_dataset.py, 20) + 1 so the policy can say "done"

ACTOR_LR=${ACTOR_LR:-1e-6}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.001}
ROLLOUT_TP=${ROLLOUT_TP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5}

PROJECT_NAME=${PROJECT_NAME:-so101_llm_rl}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-grpo_$(basename "$MODEL_PATH")}
OUTPUT_DIR=${OUTPUT_DIR:-/scratch/$USER/so101_rl/checkpoints/$EXPERIMENT_NAME}
LOGGER=${LOGGER:-'["console","wandb"]'}        # '["console"]' to disable W&B
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1000}             # effectively "until stopped"
SAVE_FREQ=${SAVE_FREQ:-20}
MAX_CKPT_TO_KEEP=${MAX_CKPT_TO_KEEP:-3}        # older checkpoints are deleted (~15 GB each for 1.5B)
TEST_FREQ=${TEST_FREQ:-10}

# Agent loop (see configs/); scripts/train_grpo_vlm.sh switches these to the image + text variant.
AGENT_LOOP_CONFIG=${AGENT_LOOP_CONFIG:-$REPO_DIR/configs/agent_loop.yaml}
AGENT_LOOP=${AGENT_LOOP:-so101_agent}
MAKE_DATASET_ARGS=${MAKE_DATASET_ARGS:-}       # e.g. --vision
EXTRA_OVERRIDES=(${EXTRA_OVERRIDES:-})         # Hydra overrides set by wrapper scripts
# ---- end user-adjustable ----

if [[ ! -f "$DATA_DIR/train.parquet" ]]; then
  python scripts/make_dataset.py --out "$DATA_DIR" $MAKE_DATASET_ARGS
fi

# MuJoCo runs headless inside Ray workers.
export MUJOCO_GL=${MUJOCO_GL:-egl}
# Validation rollout videos are written here and uploaded to W&B (see so101_rl.train).
export SO101_VIDEO_DIR=${SO101_VIDEO_DIR:-$OUTPUT_DIR/videos}

# One W&B run per experiment: a restart/resume appends to the same charts.
export WANDB_RUN_ID=${WANDB_RUN_ID:-$(echo "$EXPERIMENT_NAME" | tr -c 'A-Za-z0-9_\n-' '-')}
export WANDB_RESUME=${WANDB_RESUME:-allow}

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="$DATA_DIR/train.parquet"
    data.val_files="$DATA_DIR/val.parquet"
    data.train_batch_size=$TRAIN_BATCH_SIZE
    data.max_prompt_length=$MAX_PROMPT_LENGTH
    data.max_response_length=$MAX_RESPONSE_LENGTH
    data.filter_overlong_prompts=True
    data.truncation=error
    data.return_raw_chat=True
)

MODEL=(
    actor_rollout_ref.model.path=$MODEL_PATH
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=$ACTOR_LR
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_TOKEN_LEN_PER_GPU
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.n=$ROLLOUT_N
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP
    actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM_UTIL
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$MAX_TOKEN_LEN_PER_GPU
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.temperature=0
    actor_rollout_ref.rollout.val_kwargs.do_sample=False
    actor_rollout_ref.rollout.multi_turn.enable=True
    actor_rollout_ref.rollout.multi_turn.format=hermes
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$MAX_TURNS
    actor_rollout_ref.rollout.multi_turn.max_user_turns=$MAX_TURNS
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=1024
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=4   # = prompts.MAX_CALLS_PER_TURN
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$AGENT_LOOP_CONFIG"
    actor_rollout_ref.rollout.agent.default_agent_loop=$AGENT_LOOP
    actor_rollout_ref.rollout.agent.num_workers=8
)

REF=(
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$MAX_TOKEN_LEN_PER_GPU
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.logger="$LOGGER"
    trainer.project_name=$PROJECT_NAME
    trainer.experiment_name=$EXPERIMENT_NAME
    trainer.default_local_dir="$OUTPUT_DIR"
    trainer.n_gpus_per_node=$NGPUS
    trainer.nnodes=$NNODES
    trainer.val_before_train=True
    trainer.save_freq=$SAVE_FREQ
    trainer.max_actor_ckpt_to_keep=$MAX_CKPT_TO_KEEP
    trainer.resume_mode=auto
    trainer.test_freq=$TEST_FREQ
    trainer.total_epochs=$TOTAL_EPOCHS
    trainer.log_val_generations=4
)

# so101_rl.train = verl.trainer.main_ppo + per-task training success metrics.
python -m so101_rl.train \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${TRAINER[@]}" \
    "${EXTRA_OVERRIDES[@]}" \
    "$@"
