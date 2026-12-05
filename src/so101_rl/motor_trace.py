"""Record what a policy's tool calls become at the motor level, for replay on a real SO-101.

Wraps an `SO101Env` from the outside (no changes to the env) and logs, per tool call:
the parsed call, the IK joint targets, the exact position-setpoint stream the simulated
servos were commanded with (resampled to `RATE_HZ`), and the joint positions reached.
See docs/motor_trace_format.md for the schema and the caveats for real hardware.
"""

from __future__ import annotations

import numpy as np

from .sim.env import ARM_JOINTS, SO101Env

FORMAT = "so101-motor-trace/v1"
JOINT_NAMES = [*ARM_JOINTS, "gripper"]  # same names as LeRobot's SO-101 motors
RATE_HZ = 50


def _deg(x) -> list[float]:
    return [round(float(v), 3) for v in np.degrees(np.asarray(x, dtype=float))]


class MotorTraceRecorder:
    def __init__(self, env: SO101Env):
        self.env = env
        m = env.model
        self._qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in JOINT_NAMES])
        self._act = np.array([m.actuator(j).id for j in JOINT_NAMES])
        self.actions: list[dict] = []
        self._current: dict | None = None
        self.initial = self._snapshot()

        for name in ("move_to", "open_gripper", "close_gripper"):
            self._wrap_skill(name)
        self._wrap_invalid()
        self._wrap_drive()

    # ------------------------------------------------------------------ wrapping
    def _wrap_skill(self, name: str) -> None:
        original = getattr(self.env, name)

        def skill(*args, **kwargs):
            if args:
                kwargs = dict(zip(("x", "y", "z"), args), **kwargs)
            self._current = {"index": len(self.actions), "tool": name, "args": {k: float(v) for k, v in kwargs.items()}}
            result = original(**kwargs)
            entry, self._current = self._current, None
            entry["valid"] = bool(result.info.get("valid", False))
            if "ik_err" in result.info:
                entry["ik_error_cm"] = round(float(result.info["ik_err"]) * 100, 2)
            entry["observation"] = result.observation
            self.actions.append(entry)
            return result

        setattr(self.env, name, skill)

    def _wrap_invalid(self) -> None:
        original = self.env.invalid

        def invalid(message, *args, **kwargs):
            result = original(message, *args, **kwargs)
            if self._current is None:  # malformed / unknown call: nothing is sent to the motors
                self.actions.append(
                    {"index": len(self.actions), "tool": kwargs.get("action", args[0] if args else "<malformed>"),
                     "args": kwargs.get("args", args[1] if len(args) > 1 else {}) or {}, "valid": False,
                     "observation": result.observation}
                )
            return result

        self.env.invalid = invalid

    def _wrap_drive(self) -> None:
        env = self.env
        original = env._drive

        def drive(q_target, grip_target, duration):
            q0 = env.data.ctrl[self._act].copy()
            target = np.array([*q_target, grip_target], dtype=float)
            original(q_target, grip_target, duration)
            if self._current is None:
                return
            # Reproduce _drive's smoothstep schedule at RATE_HZ (exact at the sample points).
            n = max(1, int(round(duration * RATE_HZ)))
            s = np.arange(1, n + 1) / n
            s = s * s * (3 - 2 * s)
            setpoints = q0[None, :] + s[:, None] * (target - q0)[None, :]
            if not np.allclose(env.data.ctrl[self._act], target, atol=1e-6):
                raise RuntimeError("SO101Env._drive no longer ends at its target; update motor_trace.py")
            self._current.update(
                {
                    "joint_target_deg": dict(zip(JOINT_NAMES, _deg(target))),
                    "duration_s": round(float(duration), 3),
                    "setpoints_deg": [_deg(row) for row in setpoints],
                    "measured_after_deg": dict(zip(JOINT_NAMES, _deg(env.data.qpos[self._qadr]))),
                }
            )

        env._drive = drive

    # ------------------------------------------------------------------- output
    def _snapshot(self) -> dict:
        env = self.env
        return {
            "joints_deg": dict(zip(JOINT_NAMES, _deg(env.data.qpos[self._qadr]))),
            "cube_pos_cm": [round(float(v) * 100, 2) for v in env.cube_pos],
            "target_pos_cm": [round(float(v) * 100, 2) for v in env.target_pos],
        }

    def to_record(self, policy: str, messages: list[dict] | None = None) -> dict:
        env = self.env
        m = env.model
        score, info = env.reward()
        return {
            "format": FORMAT,
            "policy": policy,
            "task": env.task,
            "seed": env.seed,
            "instruction": env.task_instruction(),
            "joint_names": JOINT_NAMES,
            "joint_limits_deg": {
                j: _deg(m.jnt_range[m.joint(j).id]) for j in JOINT_NAMES
            },
            "control": {"mode": "position", "units": "degrees", "setpoint_rate_hz": RATE_HZ},
            "initial": self.initial,
            "actions": self.actions,
            "final": self._snapshot(),
            "outcome": {"score": score, **info},
            "messages": messages or [],
        }
