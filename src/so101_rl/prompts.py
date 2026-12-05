"""Prompt text and tool schemas shared by dataset generation, the verl agent loop and evaluation."""

from __future__ import annotations

from .sim.env import SO101Env

SYSTEM_PROMPT = """You control an SO-101 robot arm on a table through tool calls.

Coordinate frame (all values in centimetres): the robot base is at the origin, +x points forward \
away from the robot, +y points to the robot's left, +z points up, and the table surface is z=0. \
The gripper always points straight down; its reported position is the point between the fingertips.

Guidelines:
- The red cube is 3 cm wide. To grasp it, open the gripper, move above the cube, lower to about \
z=1.5, then close the gripper.
- Move in small vertical steps near objects: approach from above rather than sweeping sideways at table height.
- After every action you receive the updated state. Check it before the next action.
- If something goes wrong (e.g. "holding cube: no" after closing, or the cube was dropped), \
recover: open the gripper, move back above the cube and try again.
- You may call up to 4 tools per turn; they run in the order written and you get the state after each.
- When the task is complete, reply with a short message and no tool call."""

# Appended for the VLM policy (vlm_agent_loop.py), which also gets a camera image with every state.
VISION_NOTE = """

Along with each state you get a camera image of the scene, taken from in front of and to the \
right of the robot. The red cube and the green target disc are visible in it; use the image \
together with the text state."""

MAX_CALLS_PER_TURN = 4  # keep in sync with rollout.multi_turn.max_parallel_calls

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "move_to",
            "description": "Move the gripper tip to a position (cm, robot base frame), keeping the gripper pointing down.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "Forward distance from the base, in cm."},
                    "y": {"type": "number", "description": "Leftward distance from the base, in cm."},
                    "z": {"type": "number", "description": "Height above the table, in cm."},
                },
                "required": ["x", "y", "z"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_gripper",
            "description": "Open the gripper fingers (releases anything held).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "close_gripper",
            "description": "Close the gripper fingers to grasp an object between them.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def initial_messages(env: SO101Env, vision: bool = False) -> list[dict]:
    """Chat messages that start an episode. Tools are passed separately via the chat template.

    With `vision`, the VLM agent loop inserts the first camera image into the user message.
    """
    user = f"Task: {env.task_instruction()}\n\nCurrent state:\n{env.describe()}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT + (VISION_NOTE if vision else "")},
        {"role": "user", "content": user},
    ]


def execute_tool(env: SO101Env, name: str, args: dict) -> str:
    """Dispatch one parsed tool call to the env and return the text fed back to the model."""
    try:
        if name == "move_to":
            missing = [k for k in ("x", "y", "z") if k not in args]
            if missing:
                return env.invalid(f"move_to is missing arguments: {missing}").observation
            return env.move_to(float(args["x"]), float(args["y"]), float(args["z"])).observation
        if name == "open_gripper":
            return env.open_gripper().observation
        if name == "close_gripper":
            return env.close_gripper().observation
    except (TypeError, ValueError) as e:
        return env.invalid(f"Invalid arguments for {name}: {e}").observation
    names = [t["function"]["name"] for t in TOOL_SCHEMAS]
    return env.invalid(f"Unknown tool {name!r}. Available tools: {names}").observation
