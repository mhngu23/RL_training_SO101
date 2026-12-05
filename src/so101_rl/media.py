"""Writing episode videos (shared by the verl agent loop and scripts/evaluate.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .sim.env import SO101Env

VIDEO_FPS = 25  # = 1 / (start_recording's every=20 x 0.002 s timestep): real-time playback


def to_jsonable(x):
    """numpy arrays / scalars inside nested dicts and lists -> plain Python."""
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [round(float(v), 4) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def save_episode_video(env: SO101Env, path: Path, caption: str | None = None) -> None:
    """Render `env.recording` to an mp4, plus a `.json` sidecar.

    The sidecar holds the outcome, the caption, the trajectory log and `keyframes` (the video
    frame index right after each executed action), which the reward-search analyst reads.
    """
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, env.render_recording(), fps=VIDEO_FPS, macro_block_size=8)
    score, info = env.reward()
    meta = {
        "task": env.task,
        "seed": env.seed,
        "score": score,
        **info,
        "caption": caption or "",
        "keyframes": list(env.keyframes),
        "trajectory": to_jsonable(env.trajectory()),
    }
    path.with_suffix(".json").write_text(json.dumps(meta))
