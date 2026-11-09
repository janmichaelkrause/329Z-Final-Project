"""Replay a logged game move by move, with each move's tool calls and reasoning, at a readable pace.

Useful for demos: the output comes from a real logged run (results/<run>/<split>/game_<id>.jsonl),
so it plays the same way every time and costs nothing. A banner states that it is a replay.

  python scripts/replay.py results/tool_openai-gpt-6-luna_rlow_all_s0/medium/game_060.jsonl
  python scripts/replay.py results/tool_openai-gpt-6-luna_rlow_all_s0/medium/game_060.jsonl --speed 2
"""

import argparse
import json
import sys
import textwrap
import time
from pathlib import Path

MAX_RESULT_LINES = 4
MAX_RESULT_CHARS = 160


def fmt_args(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" if isinstance(v, str) else f"{k}={v}" for k, v in args.items())


def short(result: str) -> list[str]:
    lines = str(result).splitlines() or [""]
    out = [ln if len(ln) <= MAX_RESULT_CHARS else ln[:MAX_RESULT_CHARS] + "..." for ln in lines[:MAX_RESULT_LINES]]
    if len(lines) > MAX_RESULT_LINES:
        out.append(f"... ({len(lines) - MAX_RESULT_LINES} more)")
    return out


def clicks(d: float) -> str:
    return "1 click" if d == 1 else f"{d:.0f} clicks"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log", help="a game_<id>.jsonl trajectory file")
    p.add_argument("--speed", type=float, default=1.0, help="2 = twice as fast as the original run")
    p.add_argument("--max-pause", type=float, default=4.0, help="cap on any single pause, in seconds")
    p.add_argument("--hide-dist", action="store_true", help="don't show the true distance to the target")
    args = p.parse_args()

    recs = [json.loads(line) for line in Path(args.log).read_text().splitlines()]
    head, result = recs[0], recs[-1]
    steps = [r for r in recs if r["type"] == "step"]
    if result.get("type") != "result":
        sys.exit("This game did not finish, so there is nothing to replay.")

    # Pause per model call, from the real run's timing.
    per_call = result["wall_time"] / max(result.get("llm_calls") or len(steps), 1)
    pause = min(per_call / args.speed, args.max_pause)

    def say(text: str = "", wait: float = 0.0):
        if wait:
            time.sleep(wait)
        print(text, flush=True)

    model = head.get("model") or head.get("agent")
    tools = ", ".join(head.get("tools", [])) or "none"
    say(f"[Replay of a logged run: {args.log}]")
    say(f"Agent: {head.get('agent')} ({model}), tools: {tools}")
    say(f"Game: {head['start']}  ->  {head['target']}   (shortest path: {head['shortest_path_len']} moves, "
        f"budget: {head.get('max_steps', 30)})")

    for s in steps:
        info = s["agent"]
        dist = "" if args.hide_dist else f"   [{clicks(s['dist_before'])} from target]"
        say(f"\nMove {s['step']}: on {s['from']} ({s['n_links']} links){dist}", wait=pause / 2)
        texts = info.get("text") or []
        for t in [texts] if isinstance(texts, str) else texts:  # bare agent logs one string, tool agent a list
            for line in textwrap.wrap(" ".join(str(t).split()), 100)[:4]:
                say(f"  says: {line}")
        for c in info.get("tool_calls", []):
            if c["name"] in ("click_link", "backtrack"):
                continue
            mark = "  (error)" if c.get("error") else ""
            say(f"  > {c['name']}({fmt_args(c.get('args', {}))}){mark}", wait=pause)
            for line in short(c.get("result", "")):
                say(f"      {line}")
        verb = "backtrack to" if s["kind"] == "backtrack" else "click"
        rev = "  [revisit]" if s.get("revisit") and s["kind"] == "click" else ""
        dist_after = "" if args.hide_dist else f"   [{clicks(s['dist_after'])} from target]"
        say(f"  => {verb}: {s['to']}{rev}{dist_after}", wait=pause)

    outcome = "Reached the target" if result["status"] == "completed" else f"Failed ({result.get('fail_reason')})"
    say(f"\n{outcome} in {result['steps']} moves (shortest possible: {result['shortest_path_len']}).", wait=pause)
    if head.get("shortest_path"):
        say("Shortest path: " + " -> ".join(head["shortest_path"]))


if __name__ == "__main__":
    main()
