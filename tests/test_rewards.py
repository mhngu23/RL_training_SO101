import pytest

from so101_rl.prompts import execute_tool
from so101_rl.rewards import load_reward_set, reward_set_from_sources
from so101_rl.rewards.loader import RewardSourceError, load_reward_source
from so101_rl.sim.env import TASKS, SO101Env, build_model
from so101_rl.sim.scripted import run_scripted

CONSTANT = """
COMPONENTS = ("steps", "bonus")
def compute_reward(traj):
    n = len(traj["steps"])
    return 0.7, {"steps": float(n), "bonus": 1.0 if traj["success"] else 0.0}
"""


@pytest.fixture(scope="module")
def model():
    return build_model()


def test_trajectory_logs_every_call_in_order(model):
    env = SO101Env("lift", seed=0, model=model)
    run_scripted(env)
    execute_tool(env, "fly", {"speed": 3})
    traj = env.trajectory()
    assert [s["action"] for s in traj["steps"]] == ["move_to", "move_to", "close_gripper", "move_to", "fly"]
    assert [s["valid"] for s in traj["steps"]] == [True, True, True, True, False]
    assert traj["steps"][-1]["args"] == {"speed": 3}
    assert traj["steps"][2]["state"]["gripper_closed"]
    assert traj["steps"][3]["grasped_during"] and traj["steps"][3]["max_cube_z"] > 0.05
    assert traj["steps"][0]["ik_err"] < 0.01 and traj["steps"][2]["ik_err"] is None
    assert traj["success"] and traj["num_actions"] == 4 and traj["num_invalid"] == 1
    assert traj["initial"]["cube_pos"][2] == pytest.approx(0.015, abs=2e-3)


def test_default_reward_is_the_original_baseline(model):
    env = SO101Env("place", seed=1, model=model)
    run_scripted(env)
    score, info = env.reward()
    assert score == 1.0
    assert info["success"] == 1.0 and info["reward_error"] == 0.0
    assert not any(k.startswith("rc/") for k in info)


def test_generated_reward_scores_episode_with_same_keys_for_every_task(model):
    rs = reward_set_from_sources({"lift": CONSTANT}, "t")
    infos = {}
    for task in TASKS:
        env = SO101Env(task, seed=0, model=model, reward_set=rs)
        execute_tool(env, "open_gripper", {})
        infos[task] = env.reward()
    score, info = infos["lift"]
    assert score == 0.7
    assert info["rc/lift/steps"] == 1.0 and info["rc/lift/bonus"] == 0.0
    assert infos["reach"][1]["rc/lift/steps"] == 0.0  # other tasks: same keys, zero
    assert len({tuple(sorted(i)) for _, i in infos.values()}) == 1


@pytest.mark.parametrize(
    "body, expected",
    [
        ("return 1 / 0, {}", (0.0, 1.0)),  # raises -> 0, flagged
        ("return float('nan'), {}", (0.0, 1.0)),
        ("return 7.0, {}", (1.5, 0.0)),  # clipped to SCORE_RANGE
    ],
)
def test_misbehaving_reward_never_crashes_training(model, body, expected):
    rs = reward_set_from_sources({"reach": f"def compute_reward(traj):\n    {body}\n"}, "bad")
    score, info = SO101Env("reach", seed=0, model=model, reward_set=rs).reward()
    assert (score, info["reward_error"]) == expected


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef compute_reward(traj): return 0.0, {}",
        "def compute_reward(traj): return ().__class__, {}",
        "def compute_reward(traj): return __import__('os'), {}",
        "def f(traj): return 0.0, {}",
        "COMPONENTS = 'abc'\ndef compute_reward(traj): return 0.0, {}",
    ],
)
def test_loader_rejects_unsafe_or_malformed_sources(source):
    with pytest.raises(RewardSourceError):
        load_reward_source(source, "x")


def test_loader_has_no_file_access():
    r = load_reward_source("def compute_reward(traj):\n    open('/etc/passwd')\n    return 0.0, {}\n", "x")
    with pytest.raises(NameError):
        r.fn({})


def test_reward_dir_falls_back_to_baseline_for_missing_tasks(tmp_path, model):
    (tmp_path / "lift.py").write_text(CONSTANT)
    rs = load_reward_set(str(tmp_path))
    assert rs.rewards["lift"].source is not None
    env = SO101Env("reach", seed=0, model=model, reward_set=rs)
    run_scripted(env)
    assert env.reward()[0] == 1.0
    with pytest.raises(FileNotFoundError):
        load_reward_set(str(tmp_path / "nope"))
