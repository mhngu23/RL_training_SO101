"""SO-101 tabletop environment driven by high-level, text-friendly skills.

The LLM never sees joint angles. It calls skills (`move_to`, `open_gripper`,
`close_gripper`) whose arguments are Cartesian positions in centimetres in the
robot base frame (+x forward, +y left, +z up, table surface at z=0). Each skill
is executed by a top-down damped-least-squares IK solve followed by a smooth
joint-space trajectory simulated in MuJoCo.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from ..rewards import RewardSet

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = REPO_ROOT / "assets" / "robotstudio_so101" / "so101.xml"

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER_OPEN = 1.2  # rad, gripper actuator target
GRIPPER_CLOSED = -0.17
CUBE_HALF = 0.015  # m
TARGET_RADIUS = 0.03  # m, success tolerance for placing
LIFT_HEIGHT = 0.05  # m, cube-centre height that counts as lifted

TASKS = ("reach", "lift", "place")

# Envs sharing an MjModel must not render concurrently (render() writes the target site).
_RENDER_LOCK = threading.Lock()

# Sampling region for objects, in polar coordinates around the base (m, rad).
SPAWN_R = (0.16, 0.26)
SPAWN_THETA = (-0.9, 0.9)

# Workspace limits accepted by move_to (cm). Anything outside is clamped.
WS_MIN = np.array([-10.0, -35.0, 0.0])
WS_MAX = np.array([40.0, 35.0, 30.0])


def model_path() -> Path:
    return Path(os.environ.get("SO101_MODEL_PATH", DEFAULT_MODEL_PATH))


def build_model() -> mujoco.MjModel:
    path = model_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/fetch_assets.sh first.")
    spec = mujoco.MjSpec.from_file(str(path))
    spec.option.timestep = 0.002

    world = spec.worldbody
    spec.add_texture(
        name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], width=300, height=300,
    )
    spec.add_material(name="grid", textures=["", "grid"], texrepeat=[8, 8], reflectance=0.1)
    world.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05], material="grid")
    world.add_camera(name="front", pos=[0.75, -0.45, 0.55], xyaxes=[0.5, 0.86, 0, -0.4, 0.23, 0.89])

    cube = world.add_body(name="cube", pos=[0.25, 0, CUBE_HALF])
    cube.add_freejoint(name="cube_joint")
    cube.add_geom(
        name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, rgba=[0.9, 0.15, 0.15, 1],
        mass=0.03, friction=[1.5, 0.01, 0.001], condim=4, solref=[0.01, 1],
    )
    # Visual-only target disc.
    world.add_site(
        name="target", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[TARGET_RADIUS, 0.0005, 0],
        pos=[0.25, 0.1, 0.0005], rgba=[0.1, 0.8, 0.2, 0.6],
    )
    return spec.compile()


@dataclass
class StepResult:
    observation: str
    info: dict = field(default_factory=dict)


class SO101Env:
    """One episode of a reach / lift / place task.

    Create one env per trajectory. Envs may share a compiled `MjModel` (it is treated as
    read-only outside `render`), but each owns its own `MjData`.
    """

    def __init__(
        self,
        task: str = "place",
        seed: int = 0,
        max_actions: int = 20,
        model: mujoco.MjModel | None = None,
        reward_set: RewardSet | None = None,
    ):
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}")
        if reward_set is None:
            from ..rewards import baseline_reward_set

            reward_set = baseline_reward_set()
        self.reward_set = reward_set
        self.task = task
        self.seed = seed
        self.max_actions = max_actions
        self.model = model if model is not None else build_model()
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)

        m = self.model
        self._arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self._arm_dof = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM_JOINTS])
        self._arm_act = np.array([m.actuator(j).id for j in ARM_JOINTS])
        self._grip_act = m.actuator("gripper").id
        self._jnt_range = np.array([m.jnt_range[m.joint(j).id] for j in ARM_JOINTS])
        self._tcp = m.site("gripperframe").id
        self._cube_body = m.body("cube").id
        self._cube_qadr = m.jnt_qposadr[m.joint("cube_joint").id]
        self._cube_geom = m.geom("cube").id
        self._floor_geom = m.geom("floor").id
        self._target_site = m.site("target").id
        self._gripper_bodies = {m.body("gripper").id, m.body("moving_jaw_so101_v1").id}

        self.reset()

    # ------------------------------------------------------------------ setup
    def _sample_xy(self) -> np.ndarray:
        r = self.rng.uniform(*SPAWN_R)
        th = self.rng.uniform(*SPAWN_THETA)
        return np.array([r * np.cos(th), r * np.sin(th)])

    def reset(self) -> str:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)

        cube_xy = self._sample_xy()
        while True:
            target_xy = self._sample_xy()
            if np.linalg.norm(target_xy - cube_xy) > 0.08:
                break
        d.qpos[self._cube_qadr : self._cube_qadr + 3] = [*cube_xy, CUBE_HALF]
        d.qpos[self._cube_qadr + 3 : self._cube_qadr + 7] = [1, 0, 0, 0]
        self._target_xy = target_xy

        # Start in a tucked, upright pose above the base.
        home = np.array([0.0, -1.0, 1.0, 1.2, np.pi / 2])
        d.qpos[self._arm_qadr] = home
        d.ctrl[self._arm_act] = home
        d.ctrl[self._grip_act] = GRIPPER_OPEN
        mujoco.mj_forward(m, d)
        self._settle(200)

        self.num_actions = 0
        self.num_invalid = 0
        self.ever_grasped = False
        self.max_cube_height = self.cube_pos[2]
        self.min_reach_dist = self._reach_dist()
        self.initial_place_dist = self._place_dist()
        self.done = False
        self.recording: list[np.ndarray] | None = None  # qpos snapshots, see start_recording
        self.keyframes: list[int] = []  # index into `recording` after each executed skill
        self.action_log: list[str] = []
        self.initial_state = self.state()
        self.steps: list[dict] = []  # per-call log, see trajectory()
        return self.describe()

    # ----------------------------------------------------------- properties
    @property
    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._tcp].copy()

    @property
    def cube_pos(self) -> np.ndarray:
        return self.data.xpos[self._cube_body].copy()

    @property
    def target_pos(self) -> np.ndarray:
        return np.array([*self._target_xy, 0.0])

    @property
    def gripper_closed(self) -> bool:
        return self.data.ctrl[self._grip_act] < (GRIPPER_OPEN + GRIPPER_CLOSED) / 2

    def is_grasped(self) -> bool:
        """Cube touches both jaws and is off the table."""
        d = self.data
        touching = set()
        on_floor = False
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {c.geom1, c.geom2}
            if self._cube_geom not in pair:
                continue
            other = (pair - {self._cube_geom}).pop()
            if other == self._floor_geom:
                on_floor = True
            body = self.model.geom_bodyid[other]
            if body in self._gripper_bodies:
                touching.add(body)
        return len(touching) == 2 and not on_floor

    def _reach_dist(self) -> float:
        """Distance from TCP to a pre-grasp point 5 cm above the cube."""
        return float(np.linalg.norm(self.tcp_pos - (self.cube_pos + [0, 0, 0.05])))

    def _place_dist(self) -> float:
        return float(np.linalg.norm(self.cube_pos[:2] - self.target_pos[:2]))

    # ------------------------------------------------------------------ text
    @staticmethod
    def _fmt(p: np.ndarray) -> str:
        x, y, z = (np.asarray(p) * 100).round(1)
        return f"(x={x:.1f}, y={y:.1f}, z={z:.1f})"

    def task_instruction(self) -> str:
        if self.task == "reach":
            return "Move the gripper so it is 5 cm directly above the red cube, then say you are done."
        if self.task == "lift":
            return f"Pick up the red cube and lift it until its z is at least {LIFT_HEIGHT * 100:.0f} cm, then say you are done."
        return (
            "Pick up the red cube and place it on the green target disc, release it, "
            "then say you are done."
        )

    def describe(self) -> str:
        lines = [
            f"gripper position: {self._fmt(self.tcp_pos)} cm",
            f"gripper: {'closed' if self.gripper_closed else 'open'}",
            f"red cube position: {self._fmt(self.cube_pos)} cm",
        ]
        if self.task == "place":
            lines.append(f"green target position: {self._fmt(self.target_pos)} cm")
        lines.append(f"holding cube: {'yes' if self.is_grasped() else 'no'}")
        lines.append(f"actions remaining: {self.max_actions - self.num_actions}")
        return "\n".join(lines)

    # ------------------------------------------------------------ simulation
    def _settle(self, steps: int) -> None:
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)

    def _track(self) -> None:
        cube_z = self.cube_pos[2]
        grasped = self.is_grasped()
        self.max_cube_height = max(self.max_cube_height, cube_z)
        self.min_reach_dist = min(self.min_reach_dist, self._reach_dist())
        self.ever_grasped |= grasped
        self._step_max_cube_z = max(self._step_max_cube_z, cube_z)
        self._step_grasped |= grasped

    def _drive(self, q_target: np.ndarray, grip_target: float, duration: float) -> None:
        """Move arm + gripper to targets with a smoothstep trajectory, then settle."""
        d = self.data
        q0 = d.ctrl[self._arm_act].copy()
        g0 = d.ctrl[self._grip_act]
        n = max(1, int(duration / self.model.opt.timestep))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            d.ctrl[self._arm_act] = q0 + s * (q_target - q0)
            d.ctrl[self._grip_act] = g0 + s * (grip_target - g0)
            mujoco.mj_step(self.model, d)
            if i % 25 == 0:
                self._track()
            if self.recording is not None and i % self._record_every == 0:
                self.recording.append(d.qpos.copy())
        self._settle(150)
        self._track()
        if self.recording is not None:
            self.recording.append(d.qpos.copy())
            self.keyframes.append(len(self.recording) - 1)

    # Elbow-up seeds (shoulder_lift, elbow_flex, wrist_flex) for multi-start IK.
    _IK_SEEDS = np.array([[-1.0, 1.0, 1.2], [0.0, 0.0, 1.5], [0.5, -0.5, 1.5], [-0.5, 0.5, 1.0]])

    def solve_ik(self, target: np.ndarray, iters: int = 150) -> tuple[np.ndarray, float]:
        """Top-down IK for the TCP. Returns joint targets and final position error (m).

        Multi-start damped least squares: from the current pose plus a few elbow-up seeds,
        keep the solution with the lowest position error (orientation error as tiebreak).
        """
        m = self.model
        if not hasattr(self, "_ik_data"):
            self._ik_data = mujoco.MjData(m)
        d = self._ik_data
        d.qpos[:] = self.data.qpos
        pan = np.clip(np.arctan2(target[1], target[0]), *self._jnt_range[0])
        seeds = [self.data.qpos[self._arm_qadr].copy()]
        for s in self._IK_SEEDS:
            seeds.append(np.array([pan, *s, np.pi / 2]))
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        down = np.array([0.0, 0.0, -1.0])
        cols = self._arm_dof[:4]
        best_q, best_cost, best_err = None, np.inf, np.inf
        for q in seeds:
            q = q.copy()
            q[0] = pan
            # Align the jaws with the radial direction so they close across the cube's faces.
            q[4] = np.pi / 2
            for _ in range(iters):
                d.qpos[self._arm_qadr] = q
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                approach = d.site_xmat[self._tcp].reshape(3, 3)[:, 0]  # site x-axis points out of the jaws
                err_p = target - d.site_xpos[self._tcp]
                err_r = np.cross(approach, down)
                if np.linalg.norm(err_p) < 5e-4 and np.linalg.norm(err_r) < 1e-2:
                    break
                mujoco.mj_jacSite(m, d, jacp, jacr, self._tcp)
                J = np.vstack([jacp[:, cols], 0.1 * jacr[:, cols]])
                e = np.concatenate([err_p, 0.1 * err_r])
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
                q[:4] = np.clip(q[:4] + np.clip(dq, -0.2, 0.2), self._jnt_range[:4, 0], self._jnt_range[:4, 1])
            d.qpos[self._arm_qadr] = q
            mujoco.mj_kinematics(m, d)
            err = float(np.linalg.norm(target - d.site_xpos[self._tcp]))
            tilt = float(np.linalg.norm(np.cross(d.site_xmat[self._tcp].reshape(3, 3)[:, 0], down)))
            cost = err + 0.02 * tilt
            if cost < best_cost:
                best_q, best_cost, best_err = q, cost, err
        return best_q, best_err

    # --------------------------------------------------------------- skills
    def _pre_action(self) -> str | None:
        if self.done:
            return "The episode is over; no more actions are accepted."
        if self.num_actions >= self.max_actions:
            self.done = True
            return "Action budget exhausted. The episode is over."
        self.num_actions += 1
        self._step_max_cube_z = self.cube_pos[2]
        self._step_grasped = self.is_grasped()
        return None

    def _log_step(self, action: str, args: dict, valid: bool, ik_err: float | None = None) -> None:
        state = self.state()
        self.steps.append(
            {
                "action": action,
                "args": args,
                "valid": valid,
                "ik_err": ik_err,
                # extrema while the skill ran; invalid calls run nothing, so they equal the state
                "max_cube_z": float(self._step_max_cube_z) if valid else float(state["cube_pos"][2]),
                "grasped_during": bool(self._step_grasped) if valid else state["grasped"],
                "state": state,
            }
        )

    def move_to(self, x: float, y: float, z: float) -> StepResult:
        if (msg := self._pre_action()) is not None:
            return StepResult(msg, {"valid": False})
        self.action_log.append(f"move_to({x:.1f}, {y:.1f}, {z:.1f})")
        req = np.array([x, y, z], dtype=float)
        target_cm = np.clip(req, WS_MIN, WS_MAX)
        q, err = self.solve_ik(target_cm / 100)
        grip = self.data.ctrl[self._grip_act]
        dist = np.linalg.norm(q - self.data.ctrl[self._arm_act])
        self._drive(q, grip, duration=float(np.clip(dist / 1.5, 0.4, 1.5)))
        self._log_step("move_to", {"x": float(x), "y": float(y), "z": float(z)}, True, ik_err=float(err))
        notes = []
        if not np.allclose(req, target_cm):
            notes.append(f"Requested point was outside the workspace and was clamped to {self._fmt(target_cm / 100)} cm.")
        if err > 0.01:
            notes.append(f"Target not fully reachable; closest point is {err * 100:.1f} cm away.")
        return StepResult("\n".join(notes + [self.describe()]), {"valid": True, "ik_err": err})

    def open_gripper(self) -> StepResult:
        if (msg := self._pre_action()) is not None:
            return StepResult(msg, {"valid": False})
        self.action_log.append("open_gripper()")
        self._drive(self.data.ctrl[self._arm_act].copy(), GRIPPER_OPEN, duration=0.4)
        self._log_step("open_gripper", {}, True)
        return StepResult(self.describe(), {"valid": True})

    def close_gripper(self) -> StepResult:
        if (msg := self._pre_action()) is not None:
            return StepResult(msg, {"valid": False})
        self.action_log.append("close_gripper()")
        self._drive(self.data.ctrl[self._arm_act].copy(), GRIPPER_CLOSED, duration=0.6)
        self._log_step("close_gripper", {}, True)
        return StepResult(self.describe(), {"valid": True})

    def invalid(self, message: str, action: str = "<malformed>", args: dict | None = None) -> StepResult:
        """Record a malformed / unknown action from the policy."""
        self.num_invalid += 1
        self._log_step(action, dict(args or {}), False)
        return StepResult(message, {"valid": False})

    # --------------------------------------------------------------- reward
    def success(self) -> bool:
        if self.task == "reach":
            return self._reach_dist() < 0.02
        if self.task == "lift":
            return self.is_grasped() and self.cube_pos[2] > LIFT_HEIGHT
        resting = self.cube_pos[2] < CUBE_HALF + 0.005
        return resting and self._place_dist() < TARGET_RADIUS and not self.is_grasped()

    def state(self) -> dict:
        """Snapshot of everything a reward may depend on (positions in metres, base frame)."""
        return {
            "tcp_pos": self.tcp_pos,
            "cube_pos": self.cube_pos,
            "gripper_closed": bool(self.gripper_closed),
            "grasped": bool(self.is_grasped()),
            "reach_dist": self._reach_dist(),
            "place_dist": self._place_dist(),
        }

    def trajectory(self) -> dict:
        """The episode as plain data: the only input reward functions get.

        The schema is documented for reward-writing LLMs in `so101_rl.rewards.TRAJECTORY_DOC`;
        keep the two in sync.
        """
        return {
            "task": self.task,
            "max_actions": self.max_actions,
            "target_pos": self.target_pos,
            "constants": {"cube_half": CUBE_HALF, "lift_height": LIFT_HEIGHT, "target_radius": TARGET_RADIUS},
            "initial": self.initial_state,
            "steps": list(self.steps),
            "final": self.state(),
            "success": bool(self.success()),
            "num_actions": self.num_actions,
            "num_invalid": self.num_invalid,
            "ever_grasped": bool(self.ever_grasped),
            "max_cube_z": float(self.max_cube_height),
            "min_reach_dist": float(self.min_reach_dist),
            "initial_place_dist": float(self.initial_place_dist),
        }

    def diagnostics(self) -> dict[str, float]:
        """Reward-independent episode metrics, identical for every reward function."""
        reach_progress = float(np.clip(1 - self.min_reach_dist / 0.15, 0, 1))
        lift_progress = float(np.clip((self.max_cube_height - CUBE_HALF) / (LIFT_HEIGHT - CUBE_HALF), 0, 1))
        place_progress = float(np.clip(1 - self._place_dist() / max(self.initial_place_dist, 1e-6), 0, 1))
        return {
            "success": float(self.success()),
            "ever_grasped": float(self.ever_grasped),
            "num_actions": float(self.num_actions),
            "num_invalid": float(self.num_invalid),
            "reach_progress": reach_progress,
            "lift_progress": lift_progress,
            "place_progress": place_progress,
        }

    def reward(self) -> tuple[float, dict]:
        """Episode reward from `self.reward_set` plus diagnostics and reward components.

        The info dict has the same keys for every task under a given reward set, as verl
        requires for `reward_extra_info`.
        """
        score, components = self.reward_set(self.trajectory())
        return score, {**self.diagnostics(), **components}

    # ---------------------------------------------------------------- render
    def render(self, width: int = 480, height: int = 360, camera: str = "front") -> np.ndarray:
        with _RENDER_LOCK:
            if not hasattr(self, "_renderer"):
                self._renderer = mujoco.Renderer(self.model, height, width)
            # The model may be shared between envs, so only touch the target site while rendering.
            self.model.site_pos[self._target_site][:2] = self._target_xy
            self._renderer.update_scene(self.data, camera=camera)
            return self._renderer.render()

    def start_recording(self, every: int = 20) -> None:
        """Snapshot the state every `every` physics steps of each skill (plus once after it).

        Only qpos is stored; `render_recording` turns it into frames. Keeping the GL work in a
        single call matters because EGL contexts are bound to the thread that created them.
        """
        self._record_every = every
        self.recording = [self.data.qpos.copy()]

    def render_recording(self, width: int = 480, height: int = 360, camera: str = "front") -> list[np.ndarray]:
        d = mujoco.MjData(self.model)
        frames = []
        with _RENDER_LOCK:
            self.model.site_pos[self._target_site][:2] = self._target_xy
            renderer = mujoco.Renderer(self.model, height, width)
            try:
                for qpos in self.recording or []:
                    d.qpos[:] = qpos
                    mujoco.mj_forward(self.model, d)
                    renderer.update_scene(d, camera=camera)
                    frames.append(renderer.render())
            finally:
                renderer.close()
        return frames

    def close(self) -> None:
        if hasattr(self, "_renderer"):
            self._renderer.close()
            del self._renderer
