import numpy as np
import pytest

pytest.importorskip("verl")
from so101_rl.train import so101_batch_metrics  # noqa: E402


def test_batch_metrics_overall_and_per_task():
    batch = {
        "data_source": np.array(["so101_reach", "so101_reach", "so101_place", "so101_lift"], dtype=object),
        "success": np.array([1.0, 0.0, 1.0, 0.0], dtype=object),
        "num_actions": np.array([1, 3, 8, 4], dtype=object),
    }
    m = so101_batch_metrics(batch)
    assert m["so101_train/success"] == 0.5
    assert m["so101_train/reach/success"] == 0.5
    assert m["so101_train/place/success"] == 1.0
    assert m["so101_train/lift/num_actions"] == 4.0
    assert "so101_train/ever_grasped" not in m


def test_batch_metrics_ignores_non_so101_batches():
    assert so101_batch_metrics({"data_source": np.array(["gsm8k"])}) == {}


def test_upload_rollout_videos_without_wandb_run(tmp_path):
    from so101_rl.media import save_episode_video
    from so101_rl.sim.env import SO101Env
    from so101_rl.train import upload_rollout_videos

    env = SO101Env("reach", seed=3)
    env.start_recording()
    env.move_to(20, 0, 5)
    save_episode_video(env, tmp_path / "pending" / "reach_3.mp4", "move_to(...)")
    assert upload_rollout_videos(tmp_path, step=7) == 1
    assert (tmp_path / "step_00007" / "fail" / "reach_3.mp4").stat().st_size > 1000
    assert (tmp_path / "step_00007" / "fail" / "reach_3.json").exists()
    assert not (tmp_path / "pending").exists()
    assert upload_rollout_videos(tmp_path, step=8) == 0


def test_batch_metrics_reward_components_only_count_their_task():
    batch = {
        "data_source": np.array(["so101_lift", "so101_lift", "so101_reach"], dtype=object),
        "success": np.array([0.0, 1.0, 1.0], dtype=object),
        "rc/lift/grasp": np.array([1.0, 0.0, 0.0], dtype=object),
    }
    m = so101_batch_metrics(batch)
    assert m["so101_train/lift/rc/grasp"] == 0.5
    assert "so101_train/reach/rc/grasp" not in m
