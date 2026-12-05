import numpy as np
import pytest

from so101_rl.prompts import execute_tool, initial_messages
from so101_rl.sim.env import TASKS, SO101Env, build_model
from so101_rl.sim.scripted import run_scripted


@pytest.fixture(scope="module")
def model():
    return build_model()


def test_reset_is_deterministic(model):
    a = SO101Env("place", seed=7, model=model)
    b = SO101Env("place", seed=7, model=model)
    assert a.describe() == b.describe()
    assert initial_messages(a) == initial_messages(b)


def test_envs_sharing_a_model_keep_their_own_targets(model):
    a = SO101Env("place", seed=1, model=model)
    b = SO101Env("place", seed=2, model=model)
    a.render(64, 48)
    assert not np.allclose(a.target_pos, b.target_pos)


@pytest.mark.parametrize("task", TASKS)
def test_scripted_expert_mostly_succeeds(model, task):
    n = 20
    wins = 0
    for seed in range(n):
        env = SO101Env(task, seed=seed, model=model)
        run_scripted(env)
        score, info = env.reward()
        assert 0.0 <= score <= 1.0
        wins += info["success"]
    assert wins / n >= 0.85


def test_doing_nothing_scores_low(model):
    for task in TASKS:
        score, info = SO101Env(task, seed=0, model=model).reward()
        assert info["success"] == 0.0
        assert score < 0.5


def test_action_budget_and_invalid_calls(model):
    env = SO101Env("lift", seed=0, max_actions=2, model=model)
    execute_tool(env, "open_gripper", {})
    execute_tool(env, "open_gripper", {})
    assert "over" in execute_tool(env, "open_gripper", {})
    assert "Unknown tool" in execute_tool(env, "fly", {})
    assert "missing" in execute_tool(env, "move_to", {"x": 1})
    _, info = env.reward()
    assert info["num_invalid"] == 2
    assert info["num_actions"] == 2


def test_move_to_clamps_to_workspace(model):
    env = SO101Env("reach", seed=0, model=model)
    obs = execute_tool(env, "move_to", {"x": 500, "y": 0, "z": 5})
    assert "clamped" in obs


def test_recording_captures_frames_and_actions(model):
    env = SO101Env("lift", seed=0, model=model)
    env.start_recording()
    run_scripted(env)
    assert env.action_log[2] == "close_gripper()"
    frames = env.render_recording()
    assert len(frames) > 10
    assert frames[0].shape == (360, 480, 3)
    assert not np.array_equal(frames[0], frames[-1])


def test_render_recording_from_worker_threads(model):
    # Mirrors the agent loop: skills and rendering run on asyncio.to_thread pool threads.
    import asyncio

    async def episode(seed):
        env = SO101Env("reach", seed=seed, model=model)
        env.start_recording()
        await asyncio.to_thread(env.move_to, 20, 0, 6)
        return await asyncio.to_thread(env.render_recording, 64, 48)

    async def main():
        return await asyncio.gather(*(episode(s) for s in range(4)))

    assert all(len(frames) > 2 for frames in asyncio.run(main()))
