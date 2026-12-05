"""verl agent loop that rolls an LLM out in the SO-101 MuJoCo simulation.

Registered through `configs/agent_loop.yaml` (rollout.agent.agent_loop_config_path).

verl's stock `ToolAgentLoop` creates and releases a tool instance on every call, so it
cannot hold simulator state across turns. This subclass keeps its multi-turn token
bookkeeping but:
  * creates one `SO101Env` per trajectory from `extra_info.sim` of the dataset row,
  * dispatches tool calls straight to that env, and
  * sets the trajectory's `reward_score` from the env, so no verl reward function is needed.
    The env scores with the reward set named by `SO101_REWARD` (see `so101_rl.rewards`).

Rows with `extra_info.record_video` (a few validation episodes) are rendered and written to
`$SO101_VIDEO_DIR/pending/`; `so101_rl.train` uploads them to W&B after each validation.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.tool_agent_loop import AgentData, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from .media import save_episode_video
from .prompts import TOOL_SCHEMAS, execute_tool
from .rewards import reward_set_from_env
from .sim.env import SO101Env, build_model

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_ENV_KEY = "__so101_env__"
_LOCK_KEY = "__so101_lock__"


@functools.cache
def _shared_model():
    # Compiling the MJCF takes ~50 ms; envs share one read-only model per worker process.
    return build_model()


@functools.cache
def _shared_reward_set():
    return reward_set_from_env()


class SO101AgentLoop(ToolAgentLoop):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tools = [
            SimpleNamespace(name=s["function"]["name"], tool_schema=OpenAIFunctionToolSchema.model_validate(s))
            for s in TOOL_SCHEMAS
        ]
        self.tools = {t.name: t for t in tools}
        self.tool_schemas = [t.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for t in tools]

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        extra_info = kwargs.get("extra_info") or {}
        sim_cfg = extra_info["sim"]
        env = await asyncio.to_thread(
            SO101Env,
            task=sim_cfg["task"],
            seed=int(sim_cfg["seed"]),
            max_actions=int(sim_cfg["max_actions"]),
            model=_shared_model(),
            reward_set=_shared_reward_set(),
        )
        video_dir = os.environ.get("SO101_VIDEO_DIR")
        record = bool(extra_info.get("record_video")) and video_dir is not None
        if record:
            env.start_recording()

        # tools_kwargs is threaded through to _call_tool untouched; use it to carry the env.
        # verl runs a turn's tool calls with asyncio.gather; the lock (FIFO) makes them
        # execute one at a time, in the order the model wrote them.
        tools_kwargs = {_ENV_KEY: env, _LOCK_KEY: asyncio.Lock()}
        output = await super().run(sampling_params, **{**kwargs, "tools_kwargs": tools_kwargs})

        if record:
            path = Path(video_dir) / "pending" / f"{env.task}_{env.seed}.mp4"
            caption = " → ".join(env.action_log) or "(no actions)"
            try:
                await asyncio.to_thread(save_episode_video, env, path, caption)
            except Exception:  # a broken renderer must never kill a training run
                logger.exception("failed to write rollout video %s", path)

        score, info = env.reward()
        output.reward_score = score
        output.extra_fields["reward_extra_info"] = {"score": score, **info}
        return output

    async def _call_tool(
        self, tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data: AgentData
    ) -> tuple[ToolResponse, float, dict]:
        env: SO101Env = tools_kwargs[_ENV_KEY]
        try:
            args = json.loads(tool_call.arguments)
            if not isinstance(args, dict):
                raise TypeError("arguments must be a JSON object")
        except (json.JSONDecodeError, TypeError) as e:
            return ToolResponse(text=env.invalid(f"Invalid JSON arguments for {tool_call.name}: {e}", tool_call.name).observation), 0.0, {}
        async with tools_kwargs[_LOCK_KEY]:
            text = await asyncio.to_thread(execute_tool, env, tool_call.name, args)
        return ToolResponse(text=text), 0.0, {}
