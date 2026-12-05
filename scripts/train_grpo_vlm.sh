#!/usr/bin/env bash
# Image + text variant of train_grpo.sh: a VLM (default Qwen3-VL-2B-Instruct) gets a camera
# frame of the scene with the opening prompt and after every action, alongside the text state
# (so101_rl.vlm_agent_loop). Same env-var knobs and Hydra pass-through as train_grpo.sh.
#
#   bash scripts/train_grpo_vlm.sh
#   EXPERIMENT_NAME=grpo_qwen3vl-2b_1205 bash scripts/train_grpo_vlm.sh trainer.test_freq=5
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-VL-2B-Instruct}
export DATA_DIR=${DATA_DIR:-$REPO_DIR/data/so101_vlm}
export MAKE_DATASET_ARGS=${MAKE_DATASET_ARGS:---vision}
export AGENT_LOOP_CONFIG=${AGENT_LOOP_CONFIG:-$REPO_DIR/configs/agent_loop_vlm.yaml}
export AGENT_LOOP=${AGENT_LOOP:-so101_vlm_agent}
# Each frame is 80 tokens (320x256, see so101_rl.vision); up to 21 frames per episode.
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
export MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU:-16384}
# mm_processor_cache_gb=0: recommended by verl's Qwen3-VL recipe; images differ every turn, so vLLM's
#   mm cache only costs memory.
# mm_encoder_attn_backend=TORCH_SDPA: vLLM's bundled FA2 kernel (used for the ViT) ships for sm90 only as
#   CUDA 12.8 PTX, which the CUDA 12.7 driver cannot JIT ("PTX was compiled with an unsupported toolchain").
export EXTRA_OVERRIDES=${EXTRA_OVERRIDES:-"+actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0 +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_attn_backend=TORCH_SDPA +actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt={image:22,video:0}"}
# Images only (up to 21 frames per episode): stops vLLM profiling and reserving memory for videos.
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.6}

exec bash "$REPO_DIR/scripts/train_grpo.sh" "$@"
