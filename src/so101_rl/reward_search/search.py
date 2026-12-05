"""Eureka-style reward search: an LLM writes rewards, short GRPO runs test them, a VLM explains failures.

One round, for every task:
  1. the Writer proposes `k` candidate reward sources (seeing earlier rounds' feedback),
  2. the pre-screen drops broken / mis-ranking ones and orders the rest by margin,
  3. the top `top` per task are trained: run j uses every task's j-th survivor, so `top` runs
     cover all tasks at once (tasks with fewer survivors reuse their first one),
  4. each trained candidate is scored by the area under its task's search-split success curve,
  5. the Analyst looks at the filmed episodes of the round's best run for that task and writes a
     diagnosis that goes back to the Writer next round.
After the last round the best candidate per task (ties: fewer components, then shorter source)
is written to `<out>/best/<task>.py`, ready for `SO101_REWARD=<out>/best`.

Everything (sources, pre-screen results, curves, diagnoses) is saved under `<out>/round_<r>/`.
The Writer, Analyst and Trainer are injected; see `claude.py` and `trainer.py` for the real ones.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from ..rewards import load_reward_source
from .episodes import Episode, load_episodes
from .prescreen import PrescreenResult, prescreen
from .trainer import RunResult, RunSpec

logger = logging.getLogger(__name__)


@dataclass
class Candidate:
    task: str
    round: int
    index: int
    source: str
    path: Path
    prescreen: PrescreenResult | None = None
    auc: float | None = None  # None: not trained (or its run failed)
    final_success: float | None = None
    run: str | None = None

    @property
    def id(self) -> str:
        return f"r{self.round}/{self.task}/cand_{self.index}"

    def complexity(self) -> tuple[int, int]:
        try:
            n_components = len(load_reward_source(self.source, self.id).components)
        except Exception:
            n_components = 99
        return n_components, len(self.source.strip().splitlines())

    def summary(self) -> dict:
        return {
            "id": self.id,
            "path": str(self.path),
            "prescreen": self.prescreen.to_dict() if self.prescreen else None,
            "auc": self.auc,
            "final_success": self.final_success,
            "run": self.run,
        }


@dataclass
class RoundFeedback:
    """What the Writer gets back about one earlier round of one task."""

    round: int
    candidates: list[Candidate]
    diagnosis: dict | None = None
    diagnosed: Candidate | None = None  # the candidate whose episodes the Analyst looked at


@dataclass
class Workspace:
    """Per-task search state."""

    history: list[RoundFeedback] = field(default_factory=list)
    best: Candidate | None = None


class Writer(Protocol):
    def write(self, task: str, k: int, history: list[RoundFeedback]) -> list[str]: ...


class Analyst(Protocol):
    def analyze(self, task: str, candidate: Candidate, episodes: list[Episode], metrics: dict[str, float]) -> dict: ...


class Trainer(Protocol):
    def train(self, runs: list[RunSpec]) -> list[RunResult]: ...


def success_auc(curve: list[tuple[int, float]]) -> float | None:
    """Mean success over the run: trapezoid area under the curve divided by its step span."""
    if not curve:
        return None
    pts = sorted(curve)
    if len(pts) == 1 or pts[-1][0] == pts[0][0]:
        return float(pts[-1][1])
    area = sum((s1 - s0) * (v0 + v1) / 2 for (s0, v0), (s1, v1) in zip(pts, pts[1:]))
    return float(area / (pts[-1][0] - pts[0][0]))


def better(a: Candidate, b: Candidate | None) -> bool:
    """Is `a` a better pick than `b`? Higher AUC; ties go to the simpler reward."""
    if a.auc is None:
        return False
    if b is None or b.auc is None:
        return True
    if abs(a.auc - b.auc) > 1e-9:
        return a.auc > b.auc
    return a.complexity() < b.complexity()


class RewardSearch:
    def __init__(
        self,
        writer: Writer,
        analyst: Analyst,
        trainer: Trainer,
        references: dict[str, dict[str, list[dict]]],
        out_dir: Path,
        tasks: list[str],
        rounds: int = 3,
        k: int = 4,
        top: int = 2,
        pause: Callable[[int], None] | None = None,
        prescreen_timeout: float = 60.0,
    ):
        self.writer, self.analyst, self.trainer = writer, analyst, trainer
        self.references = references
        self.out = out_dir
        self.tasks = tasks
        self.rounds, self.k, self.top = rounds, k, top
        self.pause = pause
        self.prescreen_timeout = prescreen_timeout
        self.ws = {t: Workspace() for t in tasks}

    # --------------------------------------------------------------- steps
    def _propose(self, r: int, task: str) -> list[Candidate]:
        sources = self.writer.write(task, self.k, self.ws[task].history)
        cands = []
        for i, src in enumerate(sources):
            path = self.out / f"round_{r}" / task / f"cand_{i}.py"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(src)
            c = Candidate(task, r, i, src, path)
            c.prescreen = prescreen(src, task, self.references[task], self.prescreen_timeout)
            path.with_suffix(".prescreen.json").write_text(json.dumps(c.prescreen.to_dict(), indent=2))
            logger.info("%s prescreen: %s", c.id, "ok" if c.prescreen.ok else c.prescreen.reason)
            cands.append(c)
        return cands

    def _runs(self, r: int, shortlist: dict[str, list[Candidate]]) -> tuple[list[RunSpec], dict[str, list[Candidate]]]:
        """Run j trains every task's j-th survivor; returns specs and the candidates each run is scored for."""
        n_runs = max((len(v) for v in shortlist.values()), default=0)
        specs, scored = [], {}
        for j in range(n_runs):
            name = f"run_{j}"
            reward_dir = self.out / f"round_{r}" / name / "reward"
            reward_dir.mkdir(parents=True, exist_ok=True)
            scored[name] = []
            for task, cands in shortlist.items():
                if not cands:
                    continue  # baseline for this task
                c = cands[j] if j < len(cands) else cands[0]
                shutil.copy(c.path, reward_dir / f"{task}.py")
                if j < len(cands):
                    scored[name].append(c)
            specs.append(RunSpec(name, reward_dir, self.out / f"round_{r}" / name))
        return specs, scored

    def run_round(self, r: int) -> None:
        proposals = {t: self._propose(r, t) for t in self.tasks}
        shortlist = {
            t: sorted((c for c in cands if c.prescreen.ok), key=lambda c: c.prescreen.margin, reverse=True)[: self.top]
            for t, cands in proposals.items()
        }
        specs, scored = self._runs(r, shortlist)
        results = {res.name: res for res in self.trainer.train(specs)} if specs else {}

        for name, cands in scored.items():
            res = results.get(name)
            for c in cands:
                c.run = name
                if res is None or not res.ok:
                    logger.warning("%s: %s failed: %s", c.id, name, res.error if res else "no result")
                    continue
                curve = res.curves.get(c.task, [])
                c.auc = success_auc(curve)
                c.final_success = sorted(curve)[-1][1] if curve else None

        for task in self.tasks:
            trained = [c for c in proposals[task] if c.auc is not None]
            round_best = None
            for c in trained:
                if better(c, round_best):
                    round_best = c
            fb = RoundFeedback(r, proposals[task])
            if round_best is not None:
                res = results[round_best.run]
                episodes = load_episodes(res.video_dir, task)
                fb.diagnosis = self.analyst.analyze(task, round_best, episodes, res.train_metrics.get(task, {}))
                fb.diagnosed = round_best
                (self.out / f"round_{r}" / task / "diagnosis.json").write_text(
                    json.dumps({"candidate": round_best.id, **fb.diagnosis}, indent=2)
                )
                if better(round_best, self.ws[task].best):
                    self.ws[task].best = round_best
            self.ws[task].history.append(fb)

        summary = {
            "round": r,
            "runs": {n: {"ok": res.ok, "error": res.error, "curves": res.curves} for n, res in results.items()},
            "candidates": {t: [c.summary() for c in proposals[t]] for t in self.tasks},
            "best_so_far": {t: (w.best.summary() if w.best else None) for t, w in self.ws.items()},
        }
        (self.out / f"round_{r}" / "summary.json").write_text(json.dumps(summary, indent=2))

    def _reload_diagnoses(self, r: int) -> None:
        """Pick up diagnoses the user edited on disk while the search was paused."""
        for task in self.tasks:
            path = self.out / f"round_{r}" / task / "diagnosis.json"
            if path.exists() and self.ws[task].history:
                d = json.loads(path.read_text())
                d.pop("candidate", None)
                self.ws[task].history[-1].diagnosis = d

    def run(self) -> dict[str, Candidate | None]:
        self.out.mkdir(parents=True, exist_ok=True)
        for r in range(1, self.rounds + 1):
            logger.info("=== round %d/%d ===", r, self.rounds)
            self.run_round(r)
            if self.pause is not None and r < self.rounds:
                self.pause(r)
                self._reload_diagnoses(r)
        best_dir = self.out / "best"
        best_dir.mkdir(exist_ok=True)
        best = {t: w.best for t, w in self.ws.items()}
        for task, c in best.items():
            if c is not None:
                shutil.copy(c.path, best_dir / f"{task}.py")
        (self.out / "summary.json").write_text(
            json.dumps({t: (c.summary() if c else None) for t, c in best.items()}, indent=2)
        )
        return best
