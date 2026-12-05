"""Pluggable episode rewards.

A reward is a Python module defining

    COMPONENTS = ("approach", "grasp", ...)      # names of the terms it reports
    def compute_reward(traj: dict) -> tuple[float, dict[str, float]]

where `traj` is `SO101Env.trajectory()` (schema in `TRAJECTORY_DOC`). A `RewardSet` holds one
reward per task. Training picks it with `SO101_REWARD`:

    SO101_REWARD=baseline                 the original hand-written reward (default)
    SO101_REWARD=/path/to/dir             <dir>/{reach,lift,place}.py; missing tasks use baseline

Whatever the reward, `success()` in the env stays the referee: it is logged unchanged as a
diagnostic, so runs with different rewards are compared on the same metric.
"""

from __future__ import annotations

import functools
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..sim.env import TASKS
from . import baseline
from .loader import load_reward_source

logger = logging.getLogger(__name__)

SCORE_RANGE = (-1.0, 1.5)  # generated rewards are clipped to this at training time

RewardFn = Callable[[dict], tuple[float, dict[str, float]]]


@dataclass(frozen=True)
class TaskReward:
    fn: RewardFn
    components: tuple[str, ...]
    source: str | None = None  # None for built-in rewards


class RewardSet:
    """One reward per task. Calling it scores a trajectory.

    The returned components always have the same keys (`rc/<task>/<name>` for every task's
    components, zero for other tasks, plus `reward_error`), so verl can stack them across a batch.
    A reward that raises or returns a non-finite score gets 0 and `reward_error=1` instead of
    killing the run.
    """

    def __init__(self, rewards: dict[str, TaskReward], name: str):
        self.rewards = rewards
        self.name = name
        self.component_keys = [f"rc/{t}/{c}" for t in TASKS for c in rewards[t].components]

    def __call__(self, traj: dict) -> tuple[float, dict[str, float]]:
        task = traj["task"]
        reward = self.rewards[task]
        out = dict.fromkeys(self.component_keys, 0.0)
        out["reward_error"] = 0.0
        try:
            score, comps = reward.fn(traj)
            score = float(score)
            if not math.isfinite(score):
                raise ValueError(f"non-finite score {score}")
            for c in reward.components:
                v = float(comps.get(c, 0.0))
                out[f"rc/{task}/{c}"] = v if math.isfinite(v) else 0.0
        except Exception:
            logger.exception("reward %s/%s failed", self.name, task)
            out["reward_error"] = 1.0
            return 0.0, out
        if reward.source is not None:
            score = min(max(score, SCORE_RANGE[0]), SCORE_RANGE[1])
        return score, out


_BASELINE = TaskReward(baseline.compute_reward, baseline.COMPONENTS)


@functools.cache
def baseline_reward_set() -> RewardSet:
    return RewardSet(dict.fromkeys(TASKS, _BASELINE), "baseline")


def reward_set_from_sources(sources: dict[str, str], name: str) -> RewardSet:
    """Build a set from {task: source}; tasks without a source use the baseline."""
    rewards = {t: load_reward_source(sources[t], f"{name}/{t}") if t in sources else _BASELINE for t in TASKS}
    return RewardSet(rewards, name)


def load_reward_set(spec: str) -> RewardSet:
    """`"baseline"` or a directory of `<task>.py` reward files."""
    if spec == "baseline":
        return baseline_reward_set()
    d = Path(spec)
    if not d.is_dir():
        raise FileNotFoundError(f"SO101_REWARD={spec!r} is neither 'baseline' nor a directory")
    sources = {t: (d / f"{t}.py").read_text() for t in TASKS if (d / f"{t}.py").exists()}
    if not sources:
        raise FileNotFoundError(f"no {{{','.join(TASKS)}}}.py reward files in {d}")
    return reward_set_from_sources(sources, d.name)


def reward_set_from_env() -> RewardSet:
    return load_reward_set(os.environ.get("SO101_REWARD", "baseline"))


TRAJECTORY_DOC = """\
`compute_reward(traj)` receives one finished episode as a dict. Units are metres, positions are
numpy arrays [x, y, z] in the robot base frame (+x forward, +y left, +z up, table at z=0).

traj = {
  "task": "reach" | "lift" | "place",
  "max_actions": int,                  # action budget of the episode (20)
  "target_pos": array(3),              # green target disc centre (z=0); meaningful for "place" only
  "constants": {"cube_half": 0.015, "lift_height": 0.05, "target_radius": 0.03},
  "initial": State,                    # before the first action
  "steps": [Step, ...],                # one per tool call the policy made, in order
  "final": State,                      # after the last action
  "success": bool,                     # the task's ground-truth success check on the final state
  "num_actions": int,                  # executed (valid) skill calls
  "num_invalid": int,                  # malformed / unknown / bad-argument tool calls
  "ever_grasped": bool,                # cube held between both jaws and off the table at any time
  "max_cube_z": float,                 # highest cube-centre z seen during the episode (rests at 0.015)
  "min_reach_dist": float,             # closest the gripper got to the point 5 cm above the cube
  "initial_place_dist": float,         # xy distance cube -> target at the start
}
State = {
  "tcp_pos": array(3),                 # point between the fingertips
  "cube_pos": array(3),                # cube centre (3 cm cube, so 0.015 when resting on the table)
  "gripper_closed": bool,
  "grasped": bool,                     # cube touches both jaws and is off the table
  "reach_dist": float,                 # |tcp - (cube + [0, 0, 0.05])|
  "place_dist": float,                 # xy |cube - target|
}
Step = {
  "action": "move_to" | "open_gripper" | "close_gripper" | <any other string for an invalid call>,
  "args": dict,                        # e.g. {"x": 22.0, "y": -3.1, "z": 6.0} in CENTIMETRES (as the policy wrote them)
  "valid": bool,                       # False: the call was rejected and nothing moved
  "ik_err": float | None,              # move_to only: distance the arm fell short of the target (m)
  "max_cube_z": float,                 # highest cube z while this action ran
  "grasped_during": bool,              # cube was grasped at some point while this action ran
  "state": State,                      # after the action
}

Success definitions (the only metric rewards are judged by):
  reach: final reach_dist < 0.02
  lift:  final grasped and final cube_pos z > 0.05
  place: final cube resting (cube z < 0.02), final place_dist < 0.03, and not grasped
"""
