"""Search for SO-101 rewards with Claude (Haiku by default): one call writes reward code, another diagnoses filmed failures.

Claude is reached through headless Claude Code (`claude -p`, your Claude Code login) by default;
`--backend api` uses the Anthropic API with ANTHROPIC_API_KEY from the environment instead.

    python scripts/make_dataset.py --out data/so101      # needs the `search` split
    python scripts/reward_search.py --out /scratch/$USER/so101_rl/reward_search/run1
    # then train the winner with the unchanged launcher, same config as the baseline:
    SO101_REWARD=/scratch/$USER/so101_rl/reward_search/run1/best ACTOR_LR=2e-6 bash scripts/train_grpo.sh

Defaults: 3 rounds; per round and task 4 candidates, pre-screened offline, top 2 trained for 30
GRPO steps (one run at a time, data-parallel over GPUs 0,1), selection by area under the success curve on the
`search` split. Extra arguments after `--` are passed to train_grpo.sh as Hydra overrides.
See so101_rl/reward_search/search.py for the loop.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from so101_rl.reward_search.claude import ANALYST_MODEL, WRITER_MODEL, ClaudeAnalyst, ClaudeWriter, make_backend
from so101_rl.reward_search.prescreen import build_references
from so101_rl.reward_search.search import RewardSearch
from so101_rl.reward_search.trainer import GrpoTrainer
from so101_rl.sim.env import TASKS, SO101Env, build_model

REPO_DIR = Path(__file__).resolve().parents[1]

# The baseline's config was sized for an 80 GB H100. On 40 GB A100s the actor's weights and Adam
# state must leave the GPU between phases, or vLLM cannot wake up for the next rollout. Offloading
# changes where tensors live, not the update.
OFFLOAD_OVERRIDES = [
    "actor_rollout_ref.actor.fsdp_config.param_offload=True",
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="search directory (candidates, metrics, best/)")
    p.add_argument("--data-dir", type=Path, default=REPO_DIR / "data" / "so101")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--k", type=int, default=4, help="candidates per task per round")
    p.add_argument("--top", type=int, default=2, help="candidates per task trained per round")
    p.add_argument("--steps", type=int, default=30, help="GRPO steps per short run")
    p.add_argument("--test-freq", type=int, default=5, help="search-split validation every N steps")
    # The baseline (grpo_qwen2.5-1.5b_1205_1303) ran train_grpo.sh defaults except ACTOR_LR=2e-6.
    p.add_argument("--actor-lr", default="2e-6", help="ACTOR_LR for the short runs; match the baseline")
    # vLLM's share of each GPU. The baseline's 0.5 is 40 GB on its H100 but 20 GB on an A100, which
    # leaves too little for the actor: vLLM then fails to wake up after the first update. 0.35 still
    # holds the KV cache for a full 64x8 rollout batch; it only bounds rollout throughput.
    p.add_argument("--rollout-gpu-mem", default="0.35", help="ROLLOUT_GPU_MEM_UTIL for the short runs")
    p.add_argument("--no-offload", action="store_true", help="keep actor state on GPU (enough memory, e.g. H100)")
    # Default: one run at a time over both GPUs. The baseline config (on an 80 GB H100) does not fit
    # one 40 GB A100; FSDP over two shards the weights and optimizer state, with identical updates.
    p.add_argument("--gpus", default="0,1", help="GPU ids for the short runs")
    p.add_argument("--gpus-per-run", type=int, default=2, help="data-parallel GPUs per run; runs fill the rest in parallel")
    p.add_argument("--ref-seeds", type=int, default=6, help="pre-screen reference episodes per task and group")
    p.add_argument("--backend", choices=["claude-code", "api"], default="claude-code")
    p.add_argument("--no-wandb", action="store_true", help="short runs log to console + metrics.jsonl only")
    p.add_argument("--writer-model", default=WRITER_MODEL)
    p.add_argument("--analyst-model", default=ANALYST_MODEL)
    p.add_argument("--pause-between-rounds", action="store_true", help="wait for Enter after each round (edit diagnosis.json meanwhile)")
    args, overrides = p.parse_known_args()
    overrides = [o for o in overrides if o != "--"]
    if not args.no_offload:
        overrides = OFFLOAD_OVERRIDES + overrides

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not (args.data_dir / "search.parquet").exists():
        p.error(f"{args.data_dir}/search.parquet not found; run: python scripts/make_dataset.py --out {args.data_dir}")
    if args.backend == "api" and not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        p.error("--backend api needs ANTHROPIC_API_KEY in the environment")
    gpus = args.gpus.split(",")
    if len(gpus) % args.gpus_per_run:
        p.error("--gpus must split evenly into --gpus-per-run")
    gpu_groups = [",".join(gpus[i : i + args.gpus_per_run]) for i in range(0, len(gpus), args.gpus_per_run)]
    tasks = args.tasks.split(",")
    if set(tasks) - set(TASKS):
        p.error(f"unknown tasks; choose from {TASKS}")

    model = build_model()
    instructions = {t: SO101Env(t, seed=0, model=model).task_instruction() for t in tasks}
    logging.info("building pre-screen reference episodes")
    refs = build_references(tasks, args.ref_seeds)

    def pause(r: int) -> None:
        input(f"\nRound {r} done; results in {args.out / f'round_{r}'}. Edit any diagnosis.json, then press Enter... ")

    search = RewardSearch(
        writer=ClaudeWriter(instructions, make_backend(args.backend, args.writer_model, "high")),
        analyst=ClaudeAnalyst(make_backend(args.backend, args.analyst_model, "medium")),
        trainer=GrpoTrainer(
            args.data_dir.resolve(), args.steps, gpu_groups, args.test_freq, overrides, {"ACTOR_LR": args.actor_lr, "ROLLOUT_GPU_MEM_UTIL": args.rollout_gpu_mem},
            wandb=not args.no_wandb,
        ),
        references=refs,
        out_dir=args.out,
        tasks=tasks,
        rounds=args.rounds,
        k=args.k,
        top=args.top,
        pause=pause if args.pause_between_rounds else None,
    )
    best = search.run()
    print("\nbest reward per task (area under search-split success curve):")
    for task, c in best.items():
        print(f"  {task:6s} " + (f"{c.id}  auc={c.auc:.3f}" if c else "none trained successfully (baseline)"))
    print(f"\nTrain it: SO101_REWARD={(args.out / 'best').resolve()} ACTOR_LR={args.actor_lr} bash scripts/train_grpo.sh")


if __name__ == "__main__":
    main()
