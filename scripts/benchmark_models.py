"""Benchmark policies on the SO-101 tasks: success rate, latency (TTFB/TTFT) and token usage.

Every backend gets the same episodes (held-out validation seeds), the same system prompt,
opening message and tool definitions, and the same limits as training/evaluate.py
(20 actions, <= 4 tool calls per turn, episode ends when the model replies without a call).

    # Claude through Claude Code (`claude -p`, your logged-in account), zero-shot. The sim tools
    # come from scripts/so101_mcp_server.py; Claude Code's own system prompt and built-in tools
    # are replaced/disabled so the model sees the same prompt and tools as ours.
    python scripts/benchmark_models.py --backend claude-code --model claude-haiku-5-5 --out outputs/bench
    # our RL model behind a vLLM OpenAI-compatible server (--enable-auto-tool-choice --tool-call-parser hermes)
    python scripts/benchmark_models.py --backend openai --base-url http://localhost:8000/v1 \\
        --model /path/to/merged_ckpt --label qwen2.5-1.5b-grpo-step60 --out outputs/bench
    # merge the per-model summaries into one table
    python scripts/benchmark_models.py --report outputs/bench

Latency is measured per assistant turn on the streaming response:
  ttfb_s          request sent -> first streamed event
  ttft_s          request sent -> first generated token (for Claude this may be hidden thinking)
For Claude Code, "request sent" is when the CLI emitted its init event (first turn) or the
previous tool result (later turns), so it includes a few ms of CLI overhead.
  ttft_visible_s  request sent -> first text or tool-call token
  turn_s          request sent -> stream finished
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from so101_rl.prompts import MAX_CALLS_PER_TURN, TOOL_SCHEMAS, execute_tool, initial_messages
from so101_rl.sim.env import TASKS, SO101Env, build_model

VAL_SEED_OFFSET = 1_000_000

REPO_DIR = Path(__file__).resolve().parents[1]
MCP_SERVER = REPO_DIR / "scripts" / "so101_mcp_server.py"
MCP_TOOLS = "mcp__so101__move_to,mcp__so101__open_gripper,mcp__so101__close_gripper"


@dataclass
class Turn:
    ttfb_s: float | None = None
    ttft_s: float | None = None
    ttft_visible_s: float | None = None
    turn_s: float = 0.0
    input_tokens: int = 0  # uncached prompt tokens
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens for Claude
    n_tool_calls: int = 0
    stop_reason: str | None = None


@dataclass
class Episode:
    task: str
    seed: int
    turns: list[Turn] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    outcome: dict = field(default_factory=dict)
    end_reason: str = ""
    error: str | None = None
    cost_usd: float | None = None  # as reported by Claude Code
    raw_outputs: list[str] = field(default_factory=list)  # openai backend: model text per turn


# --------------------------------------------------------------------- backends
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


class OpenAIPolicy:
    """A model behind an OpenAI-compatible server (vLLM), streamed.

    Tools go into the chat template, but tool calls are parsed here from the raw Hermes
    `<tool_call>` text, as in verl training/validation and scripts/evaluate.py. vLLM's streaming
    tool parser drops calls when several are packed into one message, so it is not used
    (tool_choice="none"; the server needs no --enable-auto-tool-choice).
    """

    def __init__(self, model: str, base_url: str, max_tokens: int):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", max_retries=2)
        self.model = model
        self.max_tokens = max_tokens

    def start(self, system: str, user: str) -> dict:
        return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}

    async def step(self, conv: dict):
        turn = Turn()
        t0 = time.perf_counter()
        stream = await self.client.chat.completions.create(
            model=self.model, messages=conv["messages"], tools=TOOL_SCHEMAS, tool_choice="none",
            max_tokens=self.max_tokens, temperature=0.0, stream=True, stream_options={"include_usage": True},
        )
        content, finish = [], None
        async for chunk in stream:
            now = time.perf_counter() - t0
            if turn.ttfb_s is None:
                turn.ttfb_s = now
            if chunk.usage is not None:
                cached = getattr(getattr(chunk.usage, "prompt_tokens_details", None), "cached_tokens", None) or 0
                turn.input_tokens = chunk.usage.prompt_tokens - cached
                turn.cache_read_tokens = cached
                turn.output_tokens = chunk.usage.completion_tokens
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            if delta.content:
                if turn.ttft_s is None:
                    turn.ttft_s = turn.ttft_visible_s = now
                content.append(delta.content)
            finish = choice.finish_reason or finish
        turn.turn_s = time.perf_counter() - t0
        turn.stop_reason = finish

        text = "".join(content)
        calls = []
        for i, body in enumerate(TOOL_CALL_RE.findall(text)):
            try:
                call = json.loads(body)
                args = call.get("arguments") or {}
                calls.append((call["name"], args if isinstance(args, dict) else {}, f"call_{i}"))
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                calls.append(("__malformed__", {}, f"call_{i}"))
        # keep the raw text (tool calls included) as the assistant turn, exactly as generated
        conv["messages"].append({"role": "assistant", "content": text})
        conv.setdefault("raw", []).append(text)
        turn.n_tool_calls = len(calls)
        return turn, calls

    def add_results(self, conv: dict, calls, results):
        for text in results:
            conv["messages"].append({"role": "tool",
                                     "content": text if text is not None else "Not executed: too many tool calls in one turn."})


# ---------------------------------------------------------- Claude Code backend
async def run_claude_code_episode(model: str, env: SO101Env, workdir: Path, timeout_s: float) -> Episode:
    """One episode = one headless `claude -p` session acting through the so101 MCP server."""
    ep = Episode(task=env.task, seed=env.seed)
    msgs = initial_messages(env)
    tag = f"{env.task}_{env.seed}"
    state_file, cfg_file = workdir / f"{tag}.state.json", workdir / f"{tag}.mcp.json"
    cfg_file.write_text(json.dumps({"mcpServers": {"so101": {
        "command": sys.executable,
        "args": [str(MCP_SERVER), "--task", env.task, "--seed", str(env.seed),
                 "--max-actions", str(env.max_actions), "--state-file", str(state_file)],
    }}}))
    cmd = [
        "claude", "-p", msgs[1]["content"], "--model", model,
        "--system-prompt", msgs[0]["content"],      # replaces Claude Code's default system prompt
        "--tools", "",                                # no built-in tools: only the sim
        "--strict-mcp-config", "--mcp-config", str(cfg_file), "--allowedTools", MCP_TOOLS,
        "--setting-sources", "", "--no-session-persistence",
        "--output-format", "stream-json", "--include-partial-messages", "--verbose",
    ]
    cwd = workdir / "cwd"  # empty dir: no CLAUDE.md or project settings get picked up
    cwd.mkdir(exist_ok=True)
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=cwd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": str(REPO_DIR / "src")}, limit=1 << 24,
    )
    t_req, turn, result = time.perf_counter(), None, None
    turn_t0 = t_req  # request start of the current turn (t_req moves on as soon as a tool result is sent)

    async def consume():
        nonlocal t_req, turn, result, turn_t0
        async for raw in proc.stdout:
            now = time.perf_counter()
            try:
                e = json.loads(raw)
            except json.JSONDecodeError:
                continue
            kind = e.get("type")
            if kind == "system" and e.get("subtype") == "init":
                t_req = now
            elif kind == "stream_event":
                ev = e["event"]
                et = ev.get("type")
                if et == "message_start":
                    turn_t0 = t_req
                    turn = Turn(ttfb_s=now - turn_t0)
                    ep.turns.append(turn)
                elif turn is None:
                    continue
                elif et == "content_block_delta":
                    if turn.ttft_s is None:
                        turn.ttft_s = now - turn_t0
                    if turn.ttft_visible_s is None and ev["delta"].get("type") in ("text_delta", "input_json_delta"):
                        turn.ttft_visible_s = now - turn_t0
                elif et == "content_block_start" and ev["content_block"].get("type") == "tool_use":
                    turn.n_tool_calls += 1
                elif et == "message_delta":
                    turn.stop_reason = (ev.get("delta") or {}).get("stop_reason")
                    # final output count (thinking included); the `assistant` event's usage is partial
                    turn.output_tokens = (ev.get("usage") or {}).get("output_tokens") or turn.output_tokens
                elif et == "message_stop":
                    turn.turn_s = now - turn_t0
            elif kind == "assistant" and turn is not None:
                u = e["message"].get("usage") or {}
                turn.input_tokens = u.get("input_tokens") or 0
                turn.cache_write_tokens = u.get("cache_creation_input_tokens") or 0
                turn.cache_read_tokens = u.get("cache_read_input_tokens") or 0
            elif kind == "user":  # tool results went back; the next API request starts now
                t_req = now
            elif kind == "result":
                result = e

    try:
        await asyncio.wait_for(consume(), timeout=timeout_s)
        await proc.wait()
    except asyncio.TimeoutError:
        proc.kill()
        ep.error = f"timeout after {timeout_s:.0f}s"
    if result is not None:
        ep.cost_usd = result.get("total_cost_usd")
        if result.get("is_error"):
            ep.error = ep.error or f"{result.get('subtype')}: {str(result.get('result'))[:300]}"
    elif ep.error is None:
        ep.error = "no result event: " + (await proc.stderr.read()).decode()[-300:]

    state = json.loads(state_file.read_text()) if state_file.exists() else None
    if state:
        ep.actions, ep.outcome = state["actions"], state["outcome"]
        ep.end_reason = "action_budget" if state["done"] else ("error" if ep.error else "said_done")
    else:
        score, info = env.reward()
        ep.outcome, ep.end_reason = {"score": score, **info}, "error"
    return ep


# ----------------------------------------------------------------- episode loop
async def run_episode(policy, env: SO101Env, max_turns: int) -> Episode:
    ep = Episode(task=env.task, seed=env.seed)
    msgs = initial_messages(env)
    conv = policy.start(msgs[0]["content"], msgs[1]["content"])
    try:
        for _ in range(max_turns):
            turn, calls = await policy.step(conv)
            ep.turns.append(turn)
            if not calls:
                ep.end_reason = turn.stop_reason if turn.stop_reason in ("refusal", "max_tokens") else "said_done"
                if turn.stop_reason and turn.stop_reason.startswith("invalid_tool_json"):
                    ep.end_reason = "invalid_tool_json"
                break
            results = []
            for k, (name, args, _) in enumerate(calls):
                if k >= MAX_CALLS_PER_TURN:
                    results.append(None)
                    continue
                if name == "__malformed__":
                    obs = env.invalid("Malformed tool call JSON.").observation
                else:
                    obs = await asyncio.to_thread(execute_tool, env, name, args)
                ep.actions.append(f"{name}({', '.join(f'{k2}={v}' for k2, v in args.items())})")
                results.append(obs)
            policy.add_results(conv, calls, results)
            if env.done:
                ep.end_reason = "action_budget"
                break
        else:
            ep.end_reason = "turn_limit"
    except Exception as e:  # keep going; the episode is scored as it stands
        ep.error = f"{type(e).__name__}: {e}"
        ep.end_reason = "error"
    score, info = env.reward()
    ep.outcome = {"score": score, **info}
    ep.raw_outputs = conv.get("raw", [])
    return ep


async def run_all(policy, tasks, n_per_task, max_actions, concurrency, out_jsonl: Path,
                  claude_model: str | None = None, timeout_s: float = 1800) -> list[Episode]:
    model = build_model()
    sem = asyncio.Semaphore(concurrency)
    envs = [SO101Env(t, seed=VAL_SEED_OFFSET + k, max_actions=max_actions, model=model)
            for t in tasks for k in range(n_per_task)]
    done = 0
    workdir = Path(tempfile.mkdtemp(prefix="so101_cc_", dir=out_jsonl.parent))

    async def one(env):
        nonlocal done
        async with sem:
            if claude_model:
                ep = await run_claude_code_episode(claude_model, env, workdir, timeout_s)
            else:
                ep = await run_episode(policy, env, max_turns=max_actions + 1)
        done += 1
        print(f"[{done}/{len(envs)}] {ep.task} seed={ep.seed} success={ep.outcome['success']:.0f} "
              f"turns={len(ep.turns)} end={ep.end_reason}{' ERR ' + ep.error if ep.error else ''}", flush=True)
        return ep

    episodes = await asyncio.gather(*(one(e) for e in envs))
    with open(out_jsonl, "w") as f:
        for ep in episodes:
            f.write(json.dumps(asdict(ep)) + "\n")
    return episodes


# ----------------------------------------------------------------------- report
def summarize(label: str, model: str, episodes: list[Episode]) -> dict:
    turns = [t for ep in episodes for t in ep.turns]

    def pct(xs, q):
        xs = [x for x in xs if x is not None]
        return float(np.percentile(xs, q)) if xs else None

    per_ep = lambda f: float(np.mean([sum(f(t) for t in ep.turns) for ep in episodes]))  # noqa: E731
    s = {
        "label": label,
        "model": model,
        "episodes": len(episodes),
        "success": {t: float(np.mean([ep.outcome["success"] for ep in episodes if ep.task == t])) for t in TASKS
                    if any(ep.task == t for ep in episodes)},
        "success_all": float(np.mean([ep.outcome["success"] for ep in episodes])),
        "turns_per_episode": float(np.mean([len(ep.turns) for ep in episodes])),
        "actions_per_episode": float(np.mean([len(ep.actions) for ep in episodes])),
        "ttfb_s_p50": pct([t.ttfb_s for t in turns], 50),
        "ttfb_s_p90": pct([t.ttfb_s for t in turns], 90),
        "ttft_s_p50": pct([t.ttft_s for t in turns], 50),
        "ttft_visible_s_p50": pct([t.ttft_visible_s for t in turns], 50),
        "turn_s_p50": pct([t.turn_s for t in turns], 50),
        "episode_s_mean": per_ep(lambda t: t.turn_s),
        "input_tokens_per_episode": per_ep(lambda t: t.input_tokens + t.cache_write_tokens + t.cache_read_tokens),
        "cached_input_tokens_per_episode": per_ep(lambda t: t.cache_read_tokens),
        "output_tokens_per_episode": per_ep(lambda t: t.output_tokens),
        "output_tokens_per_turn": float(np.mean([t.output_tokens for t in turns])) if turns else 0.0,
        "end_reasons": {r: sum(ep.end_reason == r for ep in episodes) for r in {ep.end_reason for ep in episodes}},
        "errors": sum(ep.error is not None for ep in episodes),
    }
    costs = [ep.cost_usd for ep in episodes if ep.cost_usd is not None]
    if costs:
        s["cost_usd_total"] = float(sum(costs))
        s["cost_usd_per_episode"] = float(sum(costs) / len(episodes))
    return s


def report(out: Path) -> None:
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("*/summary.json"))]
    if not rows:
        raise SystemExit(f"no */summary.json under {out}")
    fmt = lambda v, d=2: "–" if v is None else f"{v:.{d}f}"  # noqa: E731
    lines = [
        "| model | reach | lift | place | all | TTFB p50 (s) | TTFT p50 (s) | first visible p50 (s) | turn p50 (s) "
        "| s / episode | in tok / ep (cached) | out tok / ep | $ / episode |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        sr = r["success"]
        cost = r.get("cost_usd_per_episode")
        lines.append(
            f"| {r['label']} | {sr.get('reach', 0):.0%} | {sr.get('lift', 0):.0%} | {sr.get('place', 0):.0%} "
            f"| {r['success_all']:.0%} | {fmt(r['ttfb_s_p50'])} | {fmt(r['ttft_s_p50'])} | {fmt(r['ttft_visible_s_p50'])} "
            f"| {fmt(r['turn_s_p50'])} | {fmt(r['episode_s_mean'], 1)} "
            f"| {r['input_tokens_per_episode']:,.0f} ({r['cached_input_tokens_per_episode']:,.0f}) "
            f"| {r['output_tokens_per_episode']:,.0f} | {'local' if cost is None else f'{cost:.4f}'} |"
        )
    table = "\n".join(lines)
    (out / "comparison.md").write_text(table + "\n")
    print(table)
    for r in rows:
        print(f"{r['label']}: episodes={r['episodes']} end_reasons={r['end_reasons']} errors={r['errors']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["claude-code", "openai"])
    p.add_argument("--model")
    p.add_argument("--label", help="name in the report (default: model)")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--episodes", type=int, default=30, help="episodes per task")
    p.add_argument("--max-actions", type=int, default=20)
    p.add_argument("--max-tokens", type=int, default=1024, help="per assistant turn (openai backend)")
    p.add_argument("--timeout", type=float, default=1800, help="per episode, seconds (claude-code backend)")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("outputs/bench"))
    p.add_argument("--report", type=Path, help="only merge <dir>/*/summary.json into comparison.md")
    args = p.parse_args()

    if args.report:
        report(args.report)
        return
    if not (args.backend and args.model):
        p.error("--backend and --model are required")
    label = args.label or args.model
    out = args.out / label.replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)
    policy = None if args.backend == "claude-code" else OpenAIPolicy(args.model, args.base_url, args.max_tokens)
    claude_model = args.model if args.backend == "claude-code" else None
    t0 = time.time()
    episodes = asyncio.run(
        run_all(policy, args.tasks.split(","), args.episodes, args.max_actions, args.concurrency,
                out / "episodes.jsonl", claude_model=claude_model, timeout_s=args.timeout)
    )
    s = summarize(label, args.model, episodes)
    s["wall_s"] = time.time() - t0
    s["concurrency"] = args.concurrency
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
