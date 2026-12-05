"""Short GRPO runs of candidate reward sets, via the unchanged scripts/train_grpo.sh.

Each run gets a GPU group (e.g. "0,1" = one run data-parallel over two GPUs), its own Ray temp
dir and a file logger; with several groups, runs are launched in parallel, one per group. Validation uses the `search` split, so selection never sees the `val` split.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from ..sim.env import TASKS

logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parents[3]


@dataclass
class RunSpec:
    name: str
    reward_dir: Path  # SO101_REWARD for this run
    run_dir: Path  # logs, metrics and videos go here


@dataclass
class RunResult:
    name: str
    ok: bool
    curves: dict[str, list[tuple[int, float]]] = field(default_factory=dict)  # task -> [(step, val success)]
    train_metrics: dict[str, dict[str, float]] = field(default_factory=dict)  # task -> last so101_train/<task>/* values
    video_dir: Path | None = None
    error: str = ""


def parse_metrics(path: Path) -> tuple[dict[str, list[tuple[int, float]]], dict[str, dict[str, float]]]:
    """Read verl's file-logger jsonl into per-task validation success curves and last training metrics."""
    curves: dict[str, list[tuple[int, float]]] = {t: [] for t in TASKS}
    train: dict[str, dict[str, float]] = {t: {} for t in TASKS}
    if not path.exists():
        return curves, train
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # partially written last line
        step, data = int(rec["step"]), rec["data"]
        for t in TASKS:
            v = data.get(f"val-aux/so101_{t}/success/mean@1")
            if v is not None:
                curves[t].append((step, float(v)))
            prefix = f"so101_train/{t}/"
            for k, v in data.items():
                if k.startswith(prefix) and isinstance(v, (int, float)):
                    train[t][k.removeprefix(prefix)] = float(v)
    return curves, train


class GrpoTrainer:
    def __init__(
        self,
        data_dir: Path,
        steps: int,
        gpus: list[str],  # GPU groups, e.g. ["0,1"] or ["0", "1"]
        test_freq: int = 5,
        extra_overrides: list[str] = (),
        extra_env: dict[str, str] | None = None,  # train_grpo.sh knobs, e.g. {"ACTOR_LR": "2e-6"}
        wandb: bool = True,
    ):
        self.loggers = '["console","file","wandb"]' if wandb else '["console","file"]'
        self.data_dir = data_dir
        self.extra_env = dict(extra_env or {})
        self.steps = steps
        self.gpus = gpus
        self.test_freq = test_freq
        self.extra_overrides = list(extra_overrides)

    def _launch(self, spec: RunSpec, gpu: str) -> subprocess.Popen:
        spec.run_dir.mkdir(parents=True, exist_ok=True)
        env = {
            **os.environ,
            # This checkout's code, even if the venv's editable install points at another worktree.
            "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO_DIR / "src"), os.environ.get("PYTHONPATH")])),
            "CUDA_VISIBLE_DEVICES": gpu,
            "NGPUS": str(len(gpu.split(","))),
            "SO101_REWARD": str(spec.reward_dir),
            "DATA_DIR": str(self.data_dir),
            # Unique per search: train_grpo.sh resumes the W&B run with the same name.
            "EXPERIMENT_NAME": f"rs_{spec.run_dir.parent.parent.name}_{spec.run_dir.parent.name}_{spec.name}",
            "OUTPUT_DIR": str(spec.run_dir / "train"),
            "LOGGER": self.loggers,
            "VERL_FILE_LOGGER_PATH": str(spec.run_dir / "metrics.jsonl"),
            **self.extra_env,
        }
        # Slurm steps also export ROCR_VISIBLE_DEVICES, and verl refuses to start when it is set next to
        # CUDA_VISIBLE_DEVICES.
        for var in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
            env.pop(var, None)
        cmd = [
            "bash",
            str(REPO_DIR / "scripts" / "train_grpo.sh"),
            f"trainer.total_training_steps={self.steps}",
            f"data.val_files={self.data_dir / 'search.parquet'}",
            f"trainer.test_freq={self.test_freq}",
            "trainer.save_freq=-1",
            # Concurrent runs on one node each need their own Ray cluster; keep the path short (socket limit).
            f"+ray_kwargs.ray_init._temp_dir=/tmp/ray_{os.environ.get('USER', 'so101')}_{gpu.replace(',', '-')}",
            *self.extra_overrides,
        ]
        log = open(spec.run_dir / "train.log", "w")
        logger.info("launching %s on GPU %s (log: %s)", spec.name, gpu, spec.run_dir / "train.log")
        return subprocess.Popen(cmd, cwd=REPO_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)

    def train(self, runs: list[RunSpec]) -> list[RunResult]:
        if not (self.data_dir / "search.parquet").exists():
            raise FileNotFoundError(f"{self.data_dir}/search.parquet missing; run scripts/make_dataset.py --out {self.data_dir}")
        results = []
        for i in range(0, len(runs), len(self.gpus)):
            batch = runs[i : i + len(self.gpus)]
            procs = [(spec, self._launch(spec, gpu)) for spec, gpu in zip(batch, self.gpus)]
            for spec, proc in procs:
                code = proc.wait()
                curves, train = parse_metrics(spec.run_dir / "metrics.jsonl")
                ok = code == 0 and any(curves.values())
                error = "" if ok else f"exit code {code}; see {spec.run_dir / 'train.log'}"
                results.append(RunResult(spec.name, ok, curves, train, spec.run_dir / "train" / "videos", error))
        return results
