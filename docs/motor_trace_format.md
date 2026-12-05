# Motor trace format (`so101-motor-trace/v1`)

`python scripts/evaluate.py --model <ckpt> --motor-trace --out <dir>` writes
`<dir>/motor_traces.jsonl`, one JSON object per episode. It records what the policy's tool
calls became at the motor level in simulation, so they can be converted into commands for a
real SO-101 (e.g. via LeRobot).

## Pipeline that produced the numbers

```
LLM text ──parse──► tool call (cm, robot base frame) ──top-down IK──► joint targets
         ──smoothstep interpolation at 50 Hz──► position setpoints ──► 6 position servos
```

Every action ends with the last setpoint **held for 0.3 s** so the arm settles before the
next observation. Joints are position-controlled, so on the real arm you send the same
setpoints as goal positions.

## Episode object

| key | meaning |
|---|---|
| `format` | `"so101-motor-trace/v1"` |
| `policy` | model path, or `"scripted"` |
| `task`, `seed`, `instruction` | which episode; the instruction the model saw |
| `joint_names` | `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper` (same names as LeRobot's SO-101 motors) |
| `joint_limits_deg` | `[min, max]` per joint, from the sim model |
| `control` | `{"mode": "position", "units": "degrees", "setpoint_rate_hz": 50}` |
| `initial` / `final` | `joints_deg`, `cube_pos_cm`, `target_pos_cm` |
| `actions` | list of tool calls in execution order (below) |
| `outcome` | `score`, `success`, `ever_grasped`, `num_actions`, `num_invalid`, progress terms |
| `messages` | the full chat transcript (system prompt, observations, raw model outputs) |

## Action object

| key | meaning |
|---|---|
| `index` | 0-based position in the episode |
| `tool`, `args` | parsed call, e.g. `move_to` with `{"x": 17.4, "y": -10.1, "z": 6.0}` (cm). Invalid calls may show `<malformed>`; their `observation` says what was wrong |
| `valid` | `false` for malformed or unknown calls and calls after the action budget ran out; these have **no** motor fields |
| `observation` | text returned to the model after the call |
| `ik_error_cm` | `move_to` only: distance between requested and reachable point |
| `joint_target_deg` | final commanded position of each joint |
| `duration_s` | length of the motion before the 0.3 s hold |
| `setpoints_deg` | `[n][6]` setpoints at 50 Hz in `joint_names` order; the last row equals `joint_target_deg` |
| `measured_after_deg` | joint positions the simulated arm reached after the hold |

## Caveats for real hardware

- **Calibration / zero offsets:** the sim uses MuJoCo Menagerie's `robotstudio_so101`
  (derived from `so101_new_calib.xml`). Angles are relative to that model's zero pose. Before
  sending them to a real arm, check each joint's zero and sign against the LeRobot calibration,
  and LeRobot's units: degrees, or its normalized `-100..100` / gripper `0..100` modes.
- **Gripper:** values are the moving jaw's hinge angle (about 69° open, about -10° closed in sim).
  Map them to the real gripper's range. When closing on an object, the real servo stalls before
  reaching the setpoint, as in sim.
- **Speed:** motions take 0.4–1.5 s. Keep these timings, or slow down, on first hardware tests.
- **Wrist roll** is fixed at 90° (jaws aligned radially); only `move_to` / gripper actions exist.
- **Frame:** `move_to` positions are in cm in the robot base frame (+x forward, +y left,
  +z up, table at z=0). Only the IK result depends on the sim model.
