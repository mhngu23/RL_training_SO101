import json

import numpy as np

from so101_rl.motor_trace import JOINT_NAMES, RATE_HZ, MotorTraceRecorder
from so101_rl.prompts import execute_tool
from so101_rl.sim.env import SO101Env
from so101_rl.sim.scripted import run_scripted


def test_trace_matches_simulated_commands():
    env = SO101Env("place", seed=0)
    rec = MotorTraceRecorder(env)
    run_scripted(env)
    record = json.loads(json.dumps(rec.to_record("scripted")))  # must be JSON-serialisable
    assert record["outcome"]["success"] == 1.0
    assert [a["tool"] for a in record["actions"]][:3] == ["move_to", "move_to", "close_gripper"]
    for a in record["actions"]:
        sp = np.array(a["setpoints_deg"])
        assert sp.shape == (max(1, round(a["duration_s"] * RATE_HZ)), len(JOINT_NAMES))
        # the stream ends exactly at the commanded target
        assert np.allclose(sp[-1], [a["joint_target_deg"][j] for j in JOINT_NAMES], atol=1e-2)
    # the last setpoint is what the sim's actuators hold at the end
    ctrl = np.degrees([env.data.ctrl[env.model.actuator(j).id] for j in JOINT_NAMES])
    assert np.allclose(record["actions"][-1]["setpoints_deg"][-1], ctrl, atol=1e-2)


def test_invalid_calls_are_logged_without_motion():
    env = SO101Env("reach", seed=1)
    rec = MotorTraceRecorder(env)
    execute_tool(env, "fly", {"to": "moon"})
    execute_tool(env, "move_to", {"x": 20, "y": 0, "z": 6})
    a0, a1 = rec.actions
    # the tool name is only known if SO101Env.invalid receives it; otherwise "<malformed>"
    assert a0["tool"] in ("fly", "<malformed>")
    assert not a0["valid"] and "setpoints_deg" not in a0 and "Unknown tool" in a0["observation"]
    assert a1["valid"] and len(a1["setpoints_deg"]) > 0
