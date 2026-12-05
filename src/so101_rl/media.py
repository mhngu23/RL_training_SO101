"""Writing episode videos (shared by the verl agent loop and scripts/evaluate.py)."""

from __future__ import annotations

import json
from pathlib import Path

from .sim.env import SO101Env

VIDEO_FPS = 25  # = 1 / (start_recording's every=20 x 0.002 s timestep): real-time playback


def save_episode_video(env: SO101Env, path: Path, caption: str | None = None) -> None:
    """Render `env.recording` to an mp4, plus a `.json` sidecar with the outcome (and caption)."""
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, env.render_recording(), fps=VIDEO_FPS, macro_block_size=8)
    score, info = env.reward()
    meta = {"task": env.task, "seed": env.seed, "score": score, **info, "caption": caption or ""}
    path.with_suffix(".json").write_text(json.dumps(meta))
