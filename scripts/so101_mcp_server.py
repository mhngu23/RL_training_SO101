"""MCP server exposing one SO-101 episode as tools, so Claude Code can act in the simulator.

Tools and descriptions mirror so101_rl.prompts.TOOL_SCHEMAS. After every call the episode
outcome is written to --state-file (scripts/benchmark_models.py --backend claude-code reads it).

    python scripts/so101_mcp_server.py --task place --seed 1000000 --state-file /tmp/ep.json
"""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from so101_rl.prompts import TOOL_SCHEMAS, execute_tool
from so101_rl.sim.env import SO101Env

DESC = {t["function"]["name"]: t["function"] for t in TOOL_SCHEMAS}
PARAM = DESC["move_to"]["parameters"]["properties"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-actions", type=int, default=20)
    p.add_argument("--state-file", type=Path, required=True)
    args = p.parse_args()

    env = SO101Env(args.task, seed=args.seed, max_actions=args.max_actions)
    lock = threading.Lock()  # one simulator: run calls strictly one at a time
    actions: list[str] = []

    def call(name: str, params: dict) -> str:
        with lock:
            obs = execute_tool(env, name, params)
            actions.append(f"{name}({', '.join(f'{k}={v}' for k, v in params.items())})")
            score, info = env.reward()
            args.state_file.write_text(json.dumps({"outcome": {"score": score, **info}, "actions": actions,
                                                   "done": env.done}))
            return obs

    server = MCPServer("so101")

    @server.tool(description=DESC["move_to"]["description"], structured_output=False)
    def move_to(
        x: Annotated[float, Field(description=PARAM["x"]["description"])],
        y: Annotated[float, Field(description=PARAM["y"]["description"])],
        z: Annotated[float, Field(description=PARAM["z"]["description"])],
    ) -> str:
        return call("move_to", {"x": x, "y": y, "z": z})

    @server.tool(description=DESC["open_gripper"]["description"], structured_output=False)
    def open_gripper() -> str:
        return call("open_gripper", {})

    @server.tool(description=DESC["close_gripper"]["description"], structured_output=False)
    def close_gripper() -> str:
        return call("close_gripper", {})

    score, info = env.reward()
    args.state_file.write_text(json.dumps({"outcome": {"score": score, **info}, "actions": [], "done": False}))
    server.run("stdio")


if __name__ == "__main__":
    main()
