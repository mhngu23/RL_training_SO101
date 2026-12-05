"""The original hand-written SO-101 reward, unchanged. The reference every generated reward is compared to."""

from __future__ import annotations

import numpy as np

COMPONENTS: tuple[str, ...] = ()  # its terms are already logged as env diagnostics (reach_progress, ...)


def compute_reward(traj: dict) -> tuple[float, dict[str, float]]:
    """Success = 1; otherwise dense shaping capped at 0.5; -0.05 per invalid call (up to 4)."""
    c = traj["constants"]
    reach_progress = float(np.clip(1 - traj["min_reach_dist"] / 0.15, 0, 1))
    lift_progress = float(np.clip((traj["max_cube_z"] - c["cube_half"]) / (c["lift_height"] - c["cube_half"]), 0, 1))
    place_progress = float(np.clip(1 - traj["final"]["place_dist"] / max(traj["initial_place_dist"], 1e-6), 0, 1))
    task = traj["task"]
    if task == "reach":
        shaped = 0.5 * reach_progress
    elif task == "lift":
        shaped = 0.15 * reach_progress + 0.1 * traj["ever_grasped"] + 0.25 * lift_progress
    else:
        shaped = 0.1 * reach_progress + 0.1 * traj["ever_grasped"] + 0.1 * lift_progress + 0.2 * place_progress
    score = 1.0 if traj["success"] else shaped
    score -= 0.05 * min(traj["num_invalid"], 4)
    return float(score), {}
