"""Image + text variant of `SO101AgentLoop` for vision-language models (e.g. Qwen3-VL).

The policy sees the same text state as the LLM variant, plus a camera frame of the scene
(`vision.OBS_CAMERA`) in the opening user message and after every action. Requires a VLM
`actor_rollout_ref.model.path` (verl then loads its processor).
"""

from __future__ import annotations

from verl.tools.schemas import ToolResponse

from .agent_loop import SO101AgentLoop
from .sim.env import SO101Env
from .vision import observe


class SO101VLMAgentLoop(SO101AgentLoop):
    async def _initial_messages(self, env: SO101Env, messages: list[dict]) -> list[dict]:
        image = await observe(env)
        out = []
        for msg in messages:
            if msg["role"] == "user" and isinstance(msg["content"], str):
                msg = {**msg, "content": [{"type": "image", "image": image}, {"type": "text", "text": msg["content"]}]}
            out.append(msg)
        return out

    async def _observation(self, env: SO101Env, text: str) -> ToolResponse:
        return ToolResponse(text=text, image=[await observe(env)])
