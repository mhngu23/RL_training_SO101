"""Free offline check of candidate rewards before any GRPO time is spent on them.

Each candidate scores a fixed set of reference episodes per task: scripted-expert (successful
only), partial-expert (the first half of the expert plan, or halfway to the goal for reach) and
random (random skills plus some invalid calls, or no actions at all). A candidate survives if it
loads, never raises, returns finite scores within `SCORE_RANGE` with only its declared components,
and ranks the groups expert > partial > random on average.

Scoring runs in a child process with a timeout, so an infinite loop costs one timeout. The child
is spawned, not forked: the driver may have threads (fork could deadlock).
"""

from __future__ import annotations

import math
import multiprocessing as mp
from dataclasses import asdict, dataclass, field

import numpy as np

from ..prompts import execute_tool
from ..rewards import SCORE_RANGE, load_reward_source
from ..sim.env import SO101Env, build_model
from ..sim.scripted import run_plan, scripted_plan

GROUPS = ("expert", "partial", "random")


@dataclass
class PrescreenResult:
    ok: bool
    reason: str = ""
    means: dict[str, float] = field(default_factory=dict)
    margin: float = float("-inf")  # min(expert - partial, partial - random); ranks survivors

    def to_dict(self) -> dict:
        return asdict(self)


def _random_episode(env: SO101Env, rng: np.random.Generator) -> None:
    for _ in range(int(rng.integers(0, 7))):
        r = rng.random()
        if r < 0.6:
            execute_tool(env, "move_to", {"x": rng.uniform(5, 35), "y": rng.uniform(-25, 25), "z": rng.uniform(0, 15)})
        elif r < 0.8:
            execute_tool(env, "close_gripper" if rng.random() < 0.5 else "open_gripper", {})
        else:
            execute_tool(env, "wave", {})


def build_references(tasks: list[str], seeds_per_task: int = 6, seed0: int = 3_000_000) -> dict[str, dict[str, list[dict]]]:
    """{task: {group: [trajectory, ...]}}. Seeds are disjoint from train/val/search."""
    model = build_model()
    refs: dict[str, dict[str, list[dict]]] = {}
    for task in tasks:
        groups = {g: [] for g in GROUPS}
        for k in range(seeds_per_task):
            seed = seed0 + k
            env = SO101Env(task, seed=seed, model=model)
            run_plan(env, scripted_plan(env))
            if env.success():
                groups["expert"].append(env.trajectory())

            env = SO101Env(task, seed=seed, model=model)
            plan = scripted_plan(env)
            if task == "reach":
                (_, goal), = plan
                start = env.tcp_pos * 100
                plan = [("move_to", {a: (start[i] + goal[a]) / 2 for i, a in enumerate("xyz")})]
            else:
                plan = plan[: len(plan) // 2]
            run_plan(env, plan)
            groups["partial"].append(env.trajectory())

            env = SO101Env(task, seed=seed, model=model)
            _random_episode(env, np.random.default_rng(seed))
            groups["random"].append(env.trajectory())
        refs[task] = groups
    return refs


def _score_all(source: str, task: str, refs: dict[str, list[dict]]) -> dict:
    """Runs in the child. Returns {"scores": {group: [...]}} or {"error": str}."""
    try:
        reward = load_reward_source(source, f"prescreen/{task}")
    except Exception as e:
        return {"error": f"load failed: {e}"}
    scores = {}
    for group, trajs in refs.items():
        scores[group] = []
        for i, traj in enumerate(trajs):
            try:
                score, comps = reward.fn(traj)
                score = float(score)
                if not isinstance(comps, dict):
                    return {"error": f"components must be a dict, got {type(comps).__name__}"}
                extra = set(comps) - set(reward.components)
                if extra:
                    return {"error": f"undeclared components {sorted(extra)} (COMPONENTS={reward.components})"}
                bad = [k for k, v in comps.items() if not math.isfinite(float(v))]
                if bad:
                    return {"error": f"non-finite components {bad} on a {group} episode"}
            except Exception as e:
                return {"error": f"raised on {group} episode {i}: {type(e).__name__}: {e}"}
            scores[group].append(score)
    return {"scores": scores}


def _child(conn, source, task, refs):
    conn.send(_score_all(source, task, refs))
    conn.close()


def prescreen(source: str, task: str, refs: dict[str, list[dict]], timeout: float = 60.0) -> PrescreenResult:
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(child, source, task, refs), daemon=True)
    proc.start()
    child.close()
    out = parent.recv() if parent.poll(timeout) else None
    proc.join(1)
    if proc.is_alive():
        proc.kill()
        proc.join()
    if out is None:
        return PrescreenResult(False, f"no result within {timeout:.0f}s (timeout or crash)")
    if "error" in out:
        return PrescreenResult(False, out["error"])

    scores = out["scores"]
    flat = [s for g in scores.values() for s in g]
    lo, hi = SCORE_RANGE
    if not all(math.isfinite(s) for s in flat):
        return PrescreenResult(False, "non-finite score")
    if not all(lo <= s <= hi for s in flat):
        return PrescreenResult(False, f"score outside [{lo}, {hi}]: min {min(flat):.3f}, max {max(flat):.3f}")
    means = {g: float(np.mean(v)) for g, v in scores.items() if v}
    if set(means) != set(GROUPS):
        return PrescreenResult(False, f"missing reference episodes for {set(GROUPS) - set(means)}", means)
    margin = min(means["expert"] - means["partial"], means["partial"] - means["random"])
    if margin <= 0:
        order = " > ".join(sorted(means, key=means.get, reverse=True))
        return PrescreenResult(False, f"wrong ranking ({order}); need expert > partial > random", means, margin)
    return PrescreenResult(True, "", means, margin)
