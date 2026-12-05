"""verl PPO/GRPO entrypoint with SO-101 training metrics.

Drop-in replacement for `python -m verl.trainer.main_ppo` (same Hydra config and overrides).
verl only logs `reward_extra_info` (success, grasp, ...) for validation; this entrypoint also
logs them for every training batch, overall and per task, e.g.

    so101_train/success            fraction of training rollouts that solved their task
    so101_train/place/success      same, place episodes only
    so101_train/lift/ever_grasped  ...
    so101_train/lift/rc/<term>     components of the active reward (see so101_rl.rewards)

It also uploads the rollout videos that SO101AgentLoop records for flagged validation
episodes (`extra_info.record_video`) as `rollout_videos/<task>_<seed>` after every validation.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

import hydra
import numpy as np
import ray
from verl.experimental.reward_loop import migrate_legacy_reward_impl
from verl.trainer.main_ppo import TaskRunner, run_ppo
from verl.utils.device import auto_set_device

from .sim.env import TASKS

logger = logging.getLogger(__name__)

# Episode diagnostics produced by SO101Env.reward() and attached by SO101AgentLoop.
EPISODE_METRICS = (
    "score",
    "success",
    "ever_grasped",
    "num_actions",
    "num_invalid",
    "reach_progress",
    "lift_progress",
    "place_progress",
    "reward_error",
)


def so101_batch_metrics(non_tensor_batch: dict) -> dict[str, float]:
    keys = [k for k in EPISODE_METRICS if k in non_tensor_batch]
    if not keys:
        return {}
    tasks = np.array([str(s).removeprefix("so101_") for s in non_tensor_batch["data_source"]])
    metrics = {}
    for k in keys:
        vals = np.asarray(non_tensor_batch[k], dtype=np.float64)
        metrics[f"so101_train/{k}"] = float(vals.mean())
        for task in TASKS:
            mask = tasks == task
            if mask.any():
                metrics[f"so101_train/{task}/{k}"] = float(vals[mask].mean())
    # Reward components `rc/<task>/<term>` are only meaningful on that task's episodes.
    for key in non_tensor_batch:
        if not str(key).startswith("rc/"):
            continue
        _, task, term = key.split("/", 2)
        mask = tasks == task
        if mask.any():
            vals = np.asarray(non_tensor_batch[key], dtype=np.float64)
            metrics[f"so101_train/{task}/rc/{term}"] = float(vals[mask].mean())
    return metrics


def _install_metrics_hook() -> None:
    import verl.trainer.ppo.ray_trainer as ray_trainer

    original = ray_trainer.compute_data_metrics
    if getattr(original, "_so101", False):
        return

    def compute_data_metrics(batch, *args, **kwargs):
        metrics = original(batch, *args, **kwargs)
        metrics.update(so101_batch_metrics(batch.non_tensor_batch))
        return metrics

    compute_data_metrics._so101 = True
    ray_trainer.compute_data_metrics = compute_data_metrics


def upload_rollout_videos(video_dir: Path, step: int) -> int:
    """Move `video_dir/pending/*.mp4` to `video_dir/step_<step>/{success,fail}/` and log them to W&B.

    Returns the number of videos.
    """
    pending = video_dir / "pending"
    videos = sorted(pending.glob("*.mp4"))
    if not videos:
        return 0
    dest = video_dir / f"step_{step:05d}"
    if dest.exists():
        shutil.rmtree(dest)
    pending.rename(dest)
    sorted_videos = []
    for v in videos:
        mp4 = dest / v.name
        meta = json.loads(mp4.with_suffix(".json").read_text())
        outcome_dir = dest / ("success" if meta["success"] else "fail")
        outcome_dir.mkdir(exist_ok=True)
        for f in (mp4, mp4.with_suffix(".json")):
            f.rename(outcome_dir / f.name)
        sorted_videos.append((outcome_dir / v.name, meta))

    import wandb

    if wandb.run is None:
        return len(videos)
    payload = {}
    for mp4, meta in sorted_videos:
        outcome = "SUCCESS" if meta["success"] else "fail"
        caption = f"{outcome} | score {meta['score']:.2f} | {meta['caption']}"
        payload[f"rollout_videos/{mp4.stem}"] = wandb.Video(str(mp4), caption=caption, format="mp4")
    wandb.log(payload, step=step)
    return len(videos)


def _install_video_hook() -> None:
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    original = RayPPOTrainer._validate
    if getattr(original, "_so101", False):
        return

    def _validate(self, *args, **kwargs):
        video_dir = os.environ.get("SO101_VIDEO_DIR")
        if video_dir:
            shutil.rmtree(Path(video_dir) / "pending", ignore_errors=True)  # drop leftovers from a crash
        result = original(self, *args, **kwargs)
        if video_dir:
            try:
                upload_rollout_videos(Path(video_dir), self.global_steps)
            except Exception:  # monitoring must never kill a training run
                logger.exception("failed to upload rollout videos")
        return result

    _validate._so101 = True
    RayPPOTrainer._validate = _validate


class SO101TaskRunner(TaskRunner):
    def run(self, config):
        # The trainer lives in this Ray actor's process, so patch here rather than in the driver.
        _install_metrics_hook()
        _install_video_hook()
        return super().run(config)


@hydra.main(config_path="pkg://verl.trainer.config", config_name="ppo_trainer", version_base=None)
def main(config):
    auto_set_device(config)
    config = migrate_legacy_reward_impl(config)
    run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(SO101TaskRunner))


if __name__ == "__main__":
    main()
