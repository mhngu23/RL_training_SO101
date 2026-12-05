"""Claude as reward Writer (code) and failure Analyst (keyframes). Implements the search's Writer/Analyst.

Two ways to reach Claude, same prompts:
  * `ClaudeCodeBackend` (default): headless `claude -p` runs on the Claude Code login, so no API
    key is needed. Keyframes are written to PNGs that the session opens with its Read tool;
    it gets no other tools.
  * `ApiBackend`: the Anthropic API, credentials from the environment (ANTHROPIC_API_KEY);
    streams and opts into the server-side refusal fallback.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..prompts import SYSTEM_PROMPT as POLICY_SYSTEM_PROMPT
from ..prompts import TOOL_SCHEMAS
from ..rewards import SCORE_RANGE, TRAJECTORY_DOC
from .episodes import Episode
from .search import Candidate, RoundFeedback

logger = logging.getLogger(__name__)

WRITER_MODEL = "claude-haiku-5-5"  # cheap by choice; override with --writer-model
ANALYST_MODEL = "claude-haiku-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

WRITER_SYSTEM = """You design reward functions for reinforcement learning of a robot-control policy. \
You write correct, self-contained Python and reason carefully about what behaviour a reward \
actually incentivises, including ways the policy could exploit it."""

ANALYST_SYSTEM = """You analyse rollouts of a robot-arm policy that is being trained with \
reinforcement learning, to explain why episodes fail and how the reward function may be \
contributing. Base every claim on the frames, actions and states you are given."""


def _tool_list() -> str:
    lines = []
    for t in TOOL_SCHEMAS:
        f = t["function"]
        args = ", ".join(f["parameters"]["properties"])
        lines.append(f"- {f['name']}({args}): {f['description']}")
    return "\n".join(lines)


def writer_prompt(task: str, instruction: str, k: int, history: list[RoundFeedback]) -> str:
    lo, hi = SCORE_RANGE
    parts = [
        f"""## Setting

A small LLM (Qwen2.5-1.5B-Instruct) controls a simulated SO-101 arm (MuJoCo) by calling tools, one \
episode at a time, and is fine-tuned with GRPO. Each episode gets ONE scalar reward at the end, \
computed by your function from the episode's trajectory. GRPO samples 8 episodes from the same \
start state and uses each episode's reward minus the group mean (divided by the group std) as its \
advantage, so what matters is that better behaviour gets a higher reward than worse behaviour \
*within a group*; constant offsets do nothing, and terms that are equal across a group give no signal.

The policy sees this system prompt:
<policy_system_prompt>
{POLICY_SYSTEM_PROMPT}
</policy_system_prompt>

Tools:
{_tool_list()}

Facts from early training: the base model often writes malformed tool calls, and succeeds on \
almost no lift or place episodes. Tool calls that cannot be parsed as JSON never reach the \
environment, so they do not appear in the trajectory; calls with an unknown name or bad \
arguments do appear (valid=False) and count in num_invalid.

## Task: {task}

The policy is told: "{instruction}"

## Trajectory passed to your function

{TRAJECTORY_DOC}
## What to write

Write {k} different candidate reward modules for the "{task}" task. Each is judged only by how \
fast GRPO training with it raises the success rate defined above. Make the candidates genuinely \
different in strategy (e.g. staged progress, potential-based shaping over steps, penalties for \
specific failure modes, different handling of invalid calls), not small weight changes of one idea.

Rules for every candidate:
- One ```python code block per candidate, nothing else inside the block.
- Define COMPONENTS (a tuple of term names) and compute_reward(traj) -> (float score, dict \
term name -> float) whose dict keys are a subset of COMPONENTS. The terms are logged during training.
- Only `math` and `numpy` (as np) may be imported. No file, network or OS access; no classes with \
dunder methods; no global state between calls.
- The score must be finite and within [{lo}, {hi}] for every possible trajectory, including empty \
`steps`, zero actions and failed IK.
- Before submission each candidate is checked offline: it must rank successful scripted-expert \
episodes above half-finished expert episodes, and those above random or empty episodes.
- Start each block with a one-line comment stating the idea.""",
    ]
    if history:
        parts.append("## Results of earlier rounds\n")
    for fb in history:
        parts.append(f"### Round {fb.round}")
        for c in fb.candidates:
            ps = c.prescreen
            if ps is not None and not ps.ok:
                parts.append(f"- {c.id}: rejected offline: {ps.reason}")
            elif c.auc is None:
                parts.append(f"- {c.id}: passed offline check (margin {ps.margin:.3f}), not trained this round")
            else:
                parts.append(
                    f"- {c.id}: mean search-split success over training {c.auc:.3f}, final {c.final_success:.3f}"
                )
        if fb.diagnosed is not None:
            parts.append(
                f"\nBest trained candidate {fb.diagnosed.id}:\n```python\n{fb.diagnosed.source.strip()}\n```\n"
                f"Analysis of its filmed episodes after training:\n```json\n{json.dumps(fb.diagnosis, indent=2)}\n```"
            )
        parts.append("")
    if history:
        parts.append(
            "Use these results: keep what worked, fix the failure modes the analysis found, and "
            "avoid ideas that were rejected or did not train well."
        )
    return "\n\n".join(parts)


def parse_sources(text: str) -> list[str]:
    return [m.strip() + "\n" for m in re.findall(r"```python\s*\n(.*?)```", text, re.DOTALL) if m.strip()]


def parse_json_block(text: str) -> dict:
    m = re.search(r"```json\s*\n(.*?)```", text, re.DOTALL)
    raw = m.group(1) if m else text
    try:
        out = json.loads(raw)
        return out if isinstance(out, dict) else {"analysis": out}
    except json.JSONDecodeError:
        return {"analysis_text": text.strip()}


def _png_block(frame: np.ndarray) -> dict:
    import imageio.v2 as imageio

    buf = io.BytesIO()
    imageio.imwrite(buf, frame, format="png")
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": base64.standard_b64encode(buf.getvalue()).decode()},
    }


def _fmt_arg(v) -> str:
    return f"{v:.1f}" if isinstance(v, float) else repr(v)


def _fmt_state(s: dict) -> str:
    cm = lambda p: "(" + ", ".join(f"{v * 100:.1f}" for v in p) + ")"  # noqa: E731
    return (
        f"tcp={cm(s['tcp_pos'])} cube={cm(s['cube_pos'])} gripper={'closed' if s['gripper_closed'] else 'open'} "
        f"grasped={s['grasped']}"
    )


def analyst_content(
    task: str, candidate: Candidate, episodes: list[Episode], metrics: dict[str, float], max_episodes: int = 5
) -> list[dict]:
    failed = [e for e in episodes if not e.success]
    shown = failed[: max_episodes - 1] + [e for e in episodes if e.success][:1]
    shown = shown or episodes[:max_episodes]
    n_success = sum(e.success for e in episodes)
    content: list[dict] = [
        {
            "type": "text",
            "text": f"""A robot-arm policy was trained with GRPO for a short run on the "{task}" task, using this reward:
```python
{candidate.source.strip()}
```
Training metrics at the end of the run (means over training episodes of this task; rc/<term> are the reward's \
components, success/ever_grasped/... are reward-independent diagnostics):
```json
{json.dumps(metrics, indent=2, sort_keys=True)}
```
Of {len(episodes)} filmed validation episodes, {n_success} succeeded. Below are {len(shown)} of them. For each \
you get the action sequence, the state after each action (positions in cm, robot base frame: +x forward, +y left, \
+z up, table z=0; the cube is 3 cm wide) and a camera frame after each action (thinned to at most 8; the red cube, \
green disc = place target).

Task success definitions: {TRAJECTORY_DOC.split("Success definitions (the only metric rewards are judged by):")[1].strip()}""",
        }
    ]
    for n, ep in enumerate(shown, 1):
        steps = ep.trajectory.get("steps", [])
        lines = [
            f"{i + 1}. {s['action']}({', '.join(f'{k}={_fmt_arg(v)}' for k, v in s['args'].items())})"
            f"{'' if s['valid'] else ' [INVALID]'} -> {_fmt_state(s['state'])}"
            for i, s in enumerate(steps)
        ]
        content.append(
            {
                "type": "text",
                "text": f"### Episode {n} (seed {ep.seed}): {'SUCCESS' if ep.success else 'FAIL'}, reward {ep.score:.3f}\n"
                + (f"initial: {_fmt_state(ep.trajectory['initial'])}\n" if "initial" in ep.trajectory else "")
                + ("\n".join(lines) or "(no actions)"),
            }
        )
        content.extend(_png_block(f) for f in ep.frames)
    content.append(
        {
            "type": "text",
            "text": """Diagnose this run. Reply with one ```json block:
{
  "summary": "<two sentences: what the policy does and why it fails>",
  "failure_modes": [{"description": "...", "episodes": [<episode numbers>], "evidence": "<frames/states that show it>"}],
  "reward_issues": ["<ways the reward fails to discourage these failures, or terms it seems to exploit or ignore>"],
  "suggestions": ["<concrete reward changes that would make the successful behaviour easier to learn>"]
}""",
        }
    )
    return content


def _final_text(message) -> str:
    if message.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined the request: {getattr(message, 'stop_details', None)}")
    return "".join(b.text for b in message.content if b.type == "text")


class ApiBackend:
    def __init__(self, model: str, effort: str, client=None):
        import anthropic

        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort

    def ask(self, system: str, content: str | list[dict], max_tokens: int = 64000) -> str:
        with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            betas=[FALLBACK_BETA],
            extra_body={"output_config": {"effort": self.effort}, "fallbacks": "default"},
        ) as stream:
            message = stream.get_final_message()
        logger.info("%s usage: %s", self.model, message.usage)
        return _final_text(message)


class ClaudeCodeBackend:
    """One headless Claude Code session per request (`claude -p`), on the user's Claude Code login."""

    def __init__(self, model: str, effort: str, timeout: float = 1800, executable: str = "claude"):
        if shutil.which(executable) is None:
            raise FileNotFoundError(f"{executable!r} CLI not found on PATH")
        self.model = model
        self.effort = effort
        self.timeout = timeout
        self.executable = executable

    def ask(self, system: str, content: str | list[dict], max_tokens: int = 64000) -> str:
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        with tempfile.TemporaryDirectory(prefix="so101_claude_") as tmp:
            parts, n_images = [], 0
            for b in blocks:
                if b["type"] == "text":
                    parts.append(b["text"])
                else:  # image: hand it over as a file the session reads
                    n_images += 1
                    path = Path(tmp) / f"image_{n_images:03d}.png"
                    path.write_bytes(base64.standard_b64decode(b["source"]["data"]))
                    parts.append(f"[image {n_images}: {path}]")
            if n_images:
                parts.insert(0, f"This request includes {n_images} images, referenced below as [image N: <path>]. "
                             "Open every one of them with the Read tool before answering.")
            cmd = [
                self.executable, "-p",
                "--model", self.model,
                "--effort", self.effort,
                "--output-format", "json",
                "--system-prompt", system,
                "--no-session-persistence",
                "--tools", "Read" if n_images else "",
            ]
            if n_images:
                cmd += ["--allowedTools", "Read", "--add-dir", tmp]
            proc = subprocess.run(
                cmd, input="\n\n".join(parts), capture_output=True, text=True, timeout=self.timeout, cwd=tmp
            )
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"claude -p failed (exit {proc.returncode}): {proc.stderr[-2000:] or proc.stdout[-2000:]}")
        if out.get("is_error") or proc.returncode != 0:
            raise RuntimeError(f"claude -p error: {out.get('result') or out.get('terminal_reason')}")
        logger.info("%s via claude -p: cost $%.3f, %s", self.model, out.get("total_cost_usd", 0), out.get("usage", {}))
        return out.get("result", "")


def make_backend(kind: str, model: str, effort: str):
    return ClaudeCodeBackend(model, effort) if kind == "claude-code" else ApiBackend(model, effort)


class ClaudeWriter:
    def __init__(self, instructions: dict[str, str], backend):
        self.instructions = instructions  # task -> instruction the policy sees
        self.claude = backend

    def write(self, task: str, k: int, history: list[RoundFeedback]) -> list[str]:
        text = self.claude.ask(WRITER_SYSTEM, writer_prompt(task, self.instructions[task], k, history))
        sources = parse_sources(text)
        if not sources:
            logger.warning("writer returned no python blocks for %s", task)
        return sources[:k]


class ClaudeAnalyst:
    def __init__(self, backend):
        self.claude = backend

    def analyze(self, task: str, candidate: Candidate, episodes: list[Episode], metrics: dict[str, float]) -> dict:
        if not episodes:
            return {"summary": "no filmed episodes were available for this run", "failure_modes": []}
        text = self.claude.ask(ANALYST_SYSTEM, analyst_content(task, candidate, episodes, metrics), max_tokens=16000)
        return parse_json_block(text)
