"""Build verl RL parquet files of SO-101 episodes.

Each row is one episode: a (task, seed) pair plus the opening chat messages. The agent loop
rebuilds the identical simulator state from `extra_info.sim`, so the observation in the
prompt matches what the policy is acting on.

    python scripts/make_dataset.py --out data/so101 --tasks reach,lift,place
    python scripts/make_dataset.py --out data/so101_vlm --vision   # image + text, VLM agent loop
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from so101_rl.prompts import initial_messages
from so101_rl.sim.env import TASKS, SO101Env, build_model

VAL_SEED_OFFSET = 1_000_000  # keeps validation episodes disjoint from training ones


def make_rows(
    split: str,
    n: int,
    tasks: list[str],
    weights: np.ndarray,
    max_actions: int,
    seed0: int,
    videos_per_task: int = 0,
    vision: bool = False,
) -> list[dict]:
    model = build_model()
    rng = np.random.default_rng(seed0)
    rows = []
    n_videos = dict.fromkeys(tasks, 0)
    for i in range(n):
        task = str(rng.choice(tasks, p=weights))
        seed = seed0 + i
        env = SO101Env(task=task, seed=seed, max_actions=max_actions, model=model)
        record_video = n_videos[task] < videos_per_task
        n_videos[task] += record_video
        rows.append(
            {
                "data_source": f"so101_{task}",
                "agent_name": "so101_vlm_agent" if vision else "so101_agent",
                "prompt": initial_messages(env, vision=vision),
                "ability": "robotics",
                "reward_model": {"style": "rule", "ground_truth": ""},
                "extra_info": {
                    "index": i,
                    "split": split,
                    "sim": {"task": task, "seed": seed, "max_actions": max_actions},
                    # rendered + uploaded to W&B at every validation (see so101_rl.train)
                    "record_video": bool(record_video),
                },
            }
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("data/so101"))
    p.add_argument("--tasks", default="reach,lift,place", help=f"comma-separated subset of {TASKS}")
    p.add_argument("--weights", default=None, help="comma-separated sampling weights for --tasks")
    p.add_argument("--n-train", type=int, default=4096)
    p.add_argument("--n-val", type=int, default=128)
    p.add_argument("--max-actions", type=int, default=20)
    p.add_argument("--val-videos-per-task", type=int, default=2, help="validation episodes per task to film")
    p.add_argument("--vision", action="store_true", help="image + text observations (so101_vlm_agent loop)")
    args = p.parse_args()

    tasks = args.tasks.split(",")
    unknown = set(tasks) - set(TASKS)
    if unknown:
        p.error(f"unknown tasks {unknown}; choose from {TASKS}")
    w = np.array([float(x) for x in args.weights.split(",")] if args.weights else [1.0] * len(tasks))
    if len(w) != len(tasks):
        p.error("--weights must have one entry per task")
    w = w / w.sum()

    args.out.mkdir(parents=True, exist_ok=True)
    for split, n, seed0, videos in (
        ("train", args.n_train, 0, 0),
        ("val", args.n_val, VAL_SEED_OFFSET, args.val_videos_per_task),
    ):
        df = pd.DataFrame(make_rows(split, n, tasks, w, args.max_actions, seed0, videos, args.vision))
        path = args.out / f"{split}.parquet"
        df.to_parquet(path)
        counts = df["data_source"].value_counts().to_dict()
        print(f"wrote {len(df)} rows to {path}  {counts}")


if __name__ == "__main__":
    main()
