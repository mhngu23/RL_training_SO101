"""Filmed validation episodes of a training run, as the analyst sees them."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Episode:
    task: str
    seed: int
    success: bool
    score: float
    caption: str  # action sequence
    trajectory: dict  # SO101Env.trajectory(), JSON form
    frames: list[np.ndarray] = field(default_factory=list)  # one keyframe after each executed action


def latest_video_step(video_dir: Path) -> Path | None:
    steps = sorted(video_dir.glob("step_*"))
    return steps[-1] if steps else None


def load_episodes(video_dir: Path | None, task: str, max_frames: int = 8) -> list[Episode]:
    """Episodes of `task` from the run's most recent validation, failures first.

    Keyframes come from the sidecar's `keyframes` (frame index after each action), thinned
    to at most `max_frames` evenly spaced ones (the last action is always kept).
    """
    if video_dir is None or (step := latest_video_step(video_dir)) is None:
        return []
    import imageio.v2 as imageio

    episodes = []
    for meta_path in sorted(step.glob(f"*/{task}_*.json")):
        meta = json.loads(meta_path.read_text())
        idx = meta.get("keyframes", [])
        if len(idx) > max_frames:
            pick = np.linspace(0, len(idx) - 1, max_frames).round().astype(int)
            idx = [idx[i] for i in pick]
        frames = []
        mp4 = meta_path.with_suffix(".mp4")
        if idx and mp4.exists():
            reader = imageio.get_reader(mp4)
            try:
                n = reader.count_frames()
                frames = [reader.get_data(min(i, n - 1)) for i in idx]
            finally:
                reader.close()
        episodes.append(
            Episode(
                task=meta["task"],
                seed=int(meta["seed"]),
                success=bool(meta["success"]),
                score=float(meta["score"]),
                caption=meta.get("caption", ""),
                trajectory=meta.get("trajectory", {}),
                frames=frames,
            )
        )
    episodes.sort(key=lambda e: e.success)
    return episodes
