"""Roll out a policy on SO-101 episodes and report success rates, optionally saving videos.

    # zero-shot base model / merged RL checkpoint (HF format) served by vLLM in-process
    python scripts/evaluate.py --model Qwen/Qwen2.5-1.5B-Instruct --episodes 64
    # scripted expert (upper bound, no GPU)
    python scripts/evaluate.py --policy scripted --episodes 64
    # also write mp4s of the first 4 episodes
    python scripts/evaluate.py --model <path> --videos 4 --out outputs/eval
    # save motor-level traces (joint setpoints per tool call) for real-robot replay
    python scripts/evaluate.py --model <path> --motor-trace --out outputs/eval

Episodes come from the validation seed range by default, so they never overlap training data.
Uses the same prompts, tool schemas and env as training, so scores are directly comparable.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from so101_rl.media import save_episode_video
from so101_rl.motor_trace import MotorTraceRecorder
from so101_rl.prompts import MAX_CALLS_PER_TURN, TOOL_SCHEMAS, execute_tool, initial_messages
from so101_rl.sim.env import TASKS, SO101Env, build_model
from so101_rl.sim.scripted import run_scripted

VAL_SEED_OFFSET = 1_000_000
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def parse_tool_calls(text: str) -> list[tuple[str, dict]]:
    """Hermes-format tool calls, in order. Unparseable ones become ("__malformed__", {})."""
    calls = []
    for body in TOOL_CALL_RE.findall(text)[:MAX_CALLS_PER_TURN]:
        try:
            call = json.loads(body)
            calls.append((call["name"], call.get("arguments", {}) or {}))
        except (json.JSONDecodeError, KeyError, TypeError):
            calls.append(("__malformed__", {}))
    return calls


def run_llm(envs: list[SO101Env], model: str, max_turns: int, tp: int, max_model_len: int) -> list[list[dict]]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=max_model_len, gpu_memory_utilization=0.6)
    params = SamplingParams(temperature=0.0, max_tokens=256)
    convs = [initial_messages(e) for e in envs]
    active = list(range(len(envs)))
    for _ in range(max_turns):
        if not active:
            break
        outs = llm.chat([convs[i] for i in active], params, tools=TOOL_SCHEMAS, use_tqdm=False)
        still = []
        for i, out in zip(active, outs):
            text = out.outputs[0].text
            convs[i].append({"role": "assistant", "content": text})
            calls = parse_tool_calls(text)
            if not calls:
                continue  # the model said it is done
            for name, args in calls:
                obs = (
                    envs[i].invalid("Malformed tool call JSON.").observation
                    if name == "__malformed__"
                    else execute_tool(envs[i], name, args)
                )
                convs[i].append({"role": "tool", "content": obs})
            if not envs[i].done:
                still.append(i)
        active = still
    return convs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=["llm", "scripted"], default="llm")
    p.add_argument("--model", help="HF model id or local path (required for --policy llm)")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--episodes", type=int, default=30, help="episodes per task")
    p.add_argument("--max-actions", type=int, default=20)
    p.add_argument("--seed-offset", type=int, default=VAL_SEED_OFFSET)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--videos", type=int, default=0, help="save mp4s for this many episodes per task")
    p.add_argument("--out", type=Path, default=Path("outputs/eval"))
    p.add_argument(
        "--motor-trace", action="store_true",
        help="write <out>/motor_traces.jsonl: joint setpoints per tool call (docs/motor_trace_format.md)",
    )
    args = p.parse_args()
    if args.policy == "llm" and not args.model:
        p.error("--model is required for --policy llm")

    model = build_model()
    envs, recorders = [], []
    for task in args.tasks.split(","):
        for k in range(args.episodes):
            env = SO101Env(task, seed=args.seed_offset + k, max_actions=args.max_actions, model=model)
            if k < args.videos:
                env.start_recording()
            envs.append(env)
            recorders.append(MotorTraceRecorder(env) if args.motor_trace else None)

    if args.policy == "scripted":
        convs = [[{"role": "assistant", "content": "\n".join(run_scripted(e))}] for e in envs]
    else:
        convs = run_llm(envs, args.model, args.max_actions + 1, args.tp, args.max_model_len)

    args.out.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(list)
    with open(args.out / "episodes.jsonl", "w") as f:
        for i, (env, conv) in enumerate(zip(envs, convs)):
            score, info = env.reward()
            stats[env.task].append({"score": score, **info})
            f.write(json.dumps({"task": env.task, "seed": env.seed, "score": score, **info, "messages": conv}) + "\n")
            if env.recording is not None:
                outcome = "success" if info["success"] else "fail"
                path = args.out / "videos" / outcome / f"{env.task}_{env.seed}.mp4"
                save_episode_video(env, path, " → ".join(env.action_log))

    if args.motor_trace:
        policy = "scripted" if args.policy == "scripted" else str(args.model)
        with open(args.out / "motor_traces.jsonl", "w") as f:
            for rec, conv in zip(recorders, convs):
                f.write(json.dumps(rec.to_record(policy, conv)) + "\n")
        print(f"motor traces: {args.out / 'motor_traces.jsonl'}")

    print(f"\n{'task':8s} {'n':>4s} {'success':>8s} {'score':>7s} {'actions':>8s} {'invalid':>8s}")
    for task, rows in stats.items():
        mean = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
        print(f"{task:8s} {len(rows):4d} {mean['success']:8.2f} {mean['score']:7.2f} {mean['num_actions']:8.1f} {mean['num_invalid']:8.2f}")
    print(f"\nper-episode transcripts: {args.out / 'episodes.jsonl'}")


if __name__ == "__main__":
    main()
