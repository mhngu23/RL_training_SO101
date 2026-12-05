"""Scripted expert for the SO-101 tasks. Used for tests, sanity checks and as an upper-bound baseline."""

from __future__ import annotations

from .env import SO101Env

GRASP_Z_CM = 1.5
HOVER_Z_CM = 6.0
LIFT_Z_CM = 8.0


def scripted_plan(env: SO101Env) -> list[tuple[str, dict]]:
    """The expert's skill calls for this episode, computed from the initial state."""
    cx, cy, _ = env.cube_pos * 100
    if env.task == "reach":
        return [("move_to", dict(x=cx, y=cy, z=env.cube_pos[2] * 100 + 5))]
    plan = [
        ("move_to", dict(x=cx, y=cy, z=HOVER_Z_CM)),
        ("move_to", dict(x=cx, y=cy, z=GRASP_Z_CM)),
        ("close_gripper", {}),
        ("move_to", dict(x=cx, y=cy, z=LIFT_Z_CM)),
    ]
    if env.task == "lift":
        return plan
    tx, ty, _ = env.target_pos * 100
    return plan + [
        ("move_to", dict(x=tx, y=ty, z=LIFT_Z_CM)),
        ("move_to", dict(x=tx, y=ty, z=GRASP_Z_CM + 1)),
        ("open_gripper", {}),
        ("move_to", dict(x=tx, y=ty, z=HOVER_Z_CM)),
    ]


def run_plan(env: SO101Env, plan: list[tuple[str, dict]]) -> list[str]:
    log = []
    for name, kw in plan:
        getattr(env, name)(**kw)
        log.append(f"{name}({', '.join(f'{k}={v:.1f}' for k, v in kw.items())})")
    return log


def run_scripted(env: SO101Env) -> list[str]:
    """Solve the episode with hand-written skill calls. Returns the call log."""
    return run_plan(env, scripted_plan(env))
