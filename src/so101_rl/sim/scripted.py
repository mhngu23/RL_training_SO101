"""Scripted expert for the SO-101 tasks. Used for tests, sanity checks and as an upper-bound baseline."""

from __future__ import annotations

from .env import SO101Env

GRASP_Z_CM = 1.5
HOVER_Z_CM = 6.0
LIFT_Z_CM = 8.0


def run_scripted(env: SO101Env) -> list[str]:
    """Solve the episode with hand-written skill calls. Returns the call log."""
    log = []

    def call(name, **kw):
        getattr(env, name)(**kw)
        log.append(f"{name}({', '.join(f'{k}={v:.1f}' for k, v in kw.items())})")

    cx, cy, _ = env.cube_pos * 100
    if env.task == "reach":
        call("move_to", x=cx, y=cy, z=env.cube_pos[2] * 100 + 5)
        return log
    call("move_to", x=cx, y=cy, z=HOVER_Z_CM)
    call("move_to", x=cx, y=cy, z=GRASP_Z_CM)
    call("close_gripper")
    call("move_to", x=cx, y=cy, z=LIFT_Z_CM)
    if env.task == "lift":
        return log
    tx, ty, _ = env.target_pos * 100
    call("move_to", x=tx, y=ty, z=LIFT_Z_CM)
    call("move_to", x=tx, y=ty, z=GRASP_Z_CM + 1)
    call("open_gripper")
    call("move_to", x=tx, y=ty, z=HOVER_Z_CM)
    return log
