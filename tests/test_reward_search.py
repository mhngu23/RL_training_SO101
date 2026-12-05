"""The reward-search loop with fake Writer / Analyst / Trainer and the real pre-screen."""

import json
import re

import pytest

from so101_rl.reward_search.claude import analyst_content, parse_json_block, parse_sources, writer_prompt
from so101_rl.reward_search.prescreen import build_references, prescreen
from so101_rl.reward_search.search import RewardSearch, success_auc
from so101_rl.reward_search.trainer import RunResult, parse_metrics

TASKS = ["reach", "lift"]


def good(auc: float, extra_terms: int = 0) -> str:
    """A reward that passes the pre-screen; the fake trainer reads `auc` back from the source."""
    comps = ", ".join(f'"t{i}"' for i in range(extra_terms))
    return f"""# auc={auc}
COMPONENTS = ({comps}{"," if extra_terms else ""})
def compute_reward(traj):
    if traj["success"]:
        return 1.0, {{}}
    return 0.5 * max(0.0, 1.0 - traj["min_reach_dist"] / 0.15) + 0.2 * traj["ever_grasped"], {{}}
"""


INVERTED = "def compute_reward(traj):\n    return (0.0 if traj['success'] else 1.0), {}\n"
LOOPS = "def compute_reward(traj):\n    while True:\n        pass\n"
HUGE = "def compute_reward(traj):\n    return 10.0, {}\n"


@pytest.fixture(scope="module")
def refs():
    return build_references(TASKS, seeds_per_task=2)


@pytest.mark.parametrize(
    "source, reason",
    [
        ("def compute_reward(traj):\n    return traj['nope'], {}\n", "raised"),
        (HUGE, "outside"),
        (INVERTED, "wrong ranking"),
        ("import os\n", "load failed"),
        ('COMPONENTS = ("a",)\ndef compute_reward(traj):\n    return 0.0, {"b": 1.0}\n', "undeclared"),
    ],
)
def test_prescreen_rejects_broken_rewards(refs, source, reason):
    res = prescreen(source, "lift", refs["lift"])
    assert not res.ok and reason in res.reason


def test_prescreen_times_out_on_infinite_loop(refs):
    res = prescreen(LOOPS, "reach", refs["reach"], timeout=2)
    assert not res.ok and "timeout" in res.reason


def test_prescreen_accepts_and_ranks_a_sensible_reward(refs):
    res = prescreen(good(0.5), "lift", refs["lift"])
    assert res.ok, res.reason
    assert res.means["expert"] > res.means["partial"] > res.means["random"]
    assert res.margin > 0


def test_success_auc():
    assert success_auc([]) is None
    assert success_auc([(0, 0.0), (10, 1.0)]) == 0.5
    assert success_auc([(10, 1.0), (0, 0.0), (20, 1.0)]) == 0.75
    assert success_auc([(5, 0.3)]) == 0.3


class FakeWriter:
    def __init__(self, rounds):
        self.rounds = rounds  # list (per round) of {task: [sources]}
        self.calls = []

    def write(self, task, k, history):
        self.calls.append((task, len(history), [fb.diagnosis for fb in history]))
        return self.rounds[len(history)][task][:k]


class FakeAnalyst:
    def __init__(self):
        self.calls = []

    def analyze(self, task, candidate, episodes, metrics):
        self.calls.append((task, candidate.id, len(episodes), sum(len(e.frames) for e in episodes)))
        return {"summary": f"{task}: closes the gripper too high", "seen": candidate.id}


class FakeTrainer:
    """Run curve for a task = the `# auc=` marker of that task's reward file in the run."""

    def __init__(self, video_maker=None):
        self.specs = []
        self.video_maker = video_maker

    def train(self, runs):
        self.specs.append(runs)
        out = []
        for spec in runs:
            curves = {}
            for f in spec.reward_dir.glob("*.py"):
                auc = float(re.search(r"auc=([\d.]+)", f.read_text()).group(1))
                curves[f.stem] = [(0, auc), (30, auc)]
            video_dir = self.video_maker(spec) if self.video_maker else None
            out.append(RunResult(spec.name, True, curves, {}, video_dir))
        return out


def test_search_loop_end_to_end(tmp_path, refs):
    round1 = {
        "reach": [good(0.2), INVERTED, good(0.6, extra_terms=2), good(0.4)],
        "lift": [HUGE, good(0.1)],
    }
    round2 = {
        "reach": [good(0.6), good(0.3)],  # ties round 1's best but is simpler
        "lift": [INVERTED, HUGE],  # nothing survives
    }
    writer, analyst, trainer = FakeWriter([round1, round2]), FakeAnalyst(), FakeTrainer()
    paused = []
    search = RewardSearch(
        writer, analyst, trainer, refs, tmp_path, TASKS, rounds=2, k=4, top=2, pause=paused.append
    )
    best = search.run()

    # Only the top 2 survivors per task reach the trainer; run j trains each task's j-th survivor.
    round1_runs = trainer.specs[0]
    assert [s.name for s in round1_runs] == ["run_0", "run_1"]
    assert sorted(p.name for p in round1_runs[0].reward_dir.iterdir()) == ["lift.py", "reach.py"]
    trained_reach = {(s.reward_dir / "reach.py").read_text() for s in round1_runs}
    assert INVERTED not in trained_reach and len(trained_reach) == 2

    # Round 2: lift has no survivors, so its runs fall back to the baseline (no lift.py).
    assert all(not (s.reward_dir / "lift.py").exists() for s in trainer.specs[1])

    # The analyst's diagnosis reaches the writer in the next round.
    assert analyst.calls[0][0] == "reach"
    reach_calls = [c for c in writer.calls if c[0] == "reach"]
    assert reach_calls[0][1] == 0 and reach_calls[1][2][0]["summary"].startswith("reach: closes")

    # Winners: highest AUC, ties to the simpler reward; lift keeps its round-1 winner.
    assert best["reach"].id == "r2/reach/cand_0" and best["reach"].auc == pytest.approx(0.6)
    assert best["lift"].id == "r1/lift/cand_1"
    assert (tmp_path / "best" / "reach.py").read_text() == good(0.6)

    # Everything is on disk.
    assert paused == [1]
    assert json.loads((tmp_path / "round_1" / "reach" / "cand_1.prescreen.json").read_text())["ok"] is False
    assert json.loads((tmp_path / "round_1" / "reach" / "diagnosis.json").read_text())["candidate"]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["reach"]["auc"] == pytest.approx(0.6)


def test_analyst_gets_keyframes_of_filmed_episodes(tmp_path, refs):
    from so101_rl.media import save_episode_video
    from so101_rl.sim.env import SO101Env

    def films(spec):
        video_dir = spec.run_dir / "videos"
        for seed in (0, 1):
            env = SO101Env("reach", seed=seed)
            env.start_recording()
            env.move_to(20, 0, 8)
            env.open_gripper()
            save_episode_video(env, video_dir / "step_00030" / "fail" / f"reach_{seed}.mp4", "x")
        return video_dir

    analyst = FakeAnalyst()
    search = RewardSearch(
        FakeWriter([{"reach": [good(0.5)]}]), analyst, FakeTrainer(films), refs, tmp_path, ["reach"], rounds=1
    )
    search.run()
    assert analyst.calls == [("reach", "r1/reach/cand_0", 2, 4)]  # 2 episodes x 2 actions


def test_writer_prompt_and_parsing(tmp_path, refs):
    search = RewardSearch(
        FakeWriter([{"reach": [good(0.5), INVERTED]}]), FakeAnalyst(), FakeTrainer(), refs, tmp_path, ["reach"], rounds=1
    )
    search.run()
    history = search.ws["reach"].history
    prompt = writer_prompt("reach", "Move above the cube.", 4, history)
    assert "Write 4 different candidate" in prompt and "Move above the cube." in prompt
    assert "rejected offline: wrong ranking" in prompt
    assert "closes the gripper too high" in prompt and "# auc=0.5" in prompt

    text = "idea\n```python\nA = 1\n```\nmore\n```python\nB = 2\n```"
    assert parse_sources(text) == ["A = 1\n", "B = 2\n"]
    assert parse_json_block('x\n```json\n{"summary": "s"}\n```') == {"summary": "s"}
    assert parse_json_block("not json")["analysis_text"] == "not json"


def test_analyst_content_includes_frames_and_states(refs):
    from so101_rl.media import to_jsonable
    from so101_rl.reward_search.episodes import Episode
    from so101_rl.reward_search.search import Candidate

    import numpy as np

    traj = to_jsonable(refs["lift"]["partial"][0])
    ep = Episode("lift", 0, False, 0.2, "", traj, [np.zeros((8, 8, 3), np.uint8)] * 2)
    content = analyst_content("lift", Candidate("lift", 1, 0, good(0.1), None), [ep], {"success": 0.0})
    kinds = [b["type"] for b in content]
    assert kinds.count("image") == 2
    assert "1. move_to(x=" in content[1]["text"] and "grasped=False" in content[1]["text"]


def test_parse_metrics(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text(
        json.dumps({"step": 0, "data": {"val-aux/so101_lift/success/mean@1": 0.0}}) + "\n"
        + json.dumps({"step": 5, "data": {"so101_train/lift/rc/grasp": 0.4, "so101_train/lift/success": 0.1}}) + "\n"
        + json.dumps({"step": 5, "data": {"val-aux/so101_lift/success/mean@1": 0.25}}) + "\n"
        + '{"step": 6, "da'
    )
    curves, train = parse_metrics(path)
    assert curves["lift"] == [(0, 0.0), (5, 0.25)] and curves["reach"] == []
    assert train["lift"] == {"rc/grasp": 0.4, "success": 0.1}
