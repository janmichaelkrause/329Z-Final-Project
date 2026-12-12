"""Replay a logged game move by move, with each move's tool calls and reasoning, at a readable pace.

Useful for demos: the output comes from a real logged run (results/<run>/<split>/game_<id>.jsonl),
so it plays the same way every time and costs nothing. A banner states that it is a replay.

  python scripts/replay.py results/tool_openai-gpt-6-luna_rlow_all_s0/medium/game_060.jsonl
  python scripts/replay.py results/tool_openai-gpt-6-luna_rlow_all_s0/medium/game_060.jsonl --speed 2

--compact prints one line per move (who chose it, clicks to go, pages the backward search has found), which
fits a whole game on one screen; --pace sets a fixed pause per move:

  python scripts/replay.py results/guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0/hard/game_019.jsonl --compact --pace 1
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


def describe(head: dict) -> str:
    """Compact view: one line saying who plays."""
    agent, model, q = head.get("agent"), head.get("model"), head.get("queries_per_move")
    lookups = "" if q is None else f", {q} lookup{'' if q == 1 else 's'} per move"
    if agent == "guide":
        return f"Our agent: code searches backward{lookups}; {model} picks a link when no route is known"
    if agent == "landmark":
        return f"Script, no LLM: searches backward{lookups}; clicks the biggest page when no route is known"
    if agent == "bare":
        return f"Bare LLM ({model}): picks every link itself, no search"
    return f"{agent} ({model})" if model else str(agent)


def chooser(head: dict, info: dict) -> str:
    """Compact view: who chose this move."""
    mode = info.get("mode")
    if mode == "llm":
        return "LLM picks"
    if mode in ("landmark", "preview"):
        return "code: route"
    if mode == "hub":
        return "code: biggest"
    if mode in ("sim", "lmsim"):
        return "code: similar"
    return "LLM picks" if head.get("model") else ""


def compact(head: dict, steps: list[dict], say, pause: float, hide_dist: bool) -> None:
    """One line per move: where it went, who chose, true clicks to go, pages the backward search has found."""
    say(describe(head))
    say(f"{head['start']}  ->  {head['target']}   (shortest path: {head['shortest_path_len']} clicks, "
        f"budget: {head.get('max_steps', 30)} moves)")
    if not hide_dist:
        say("('to go' is the true distance, shown for the audience; the agents never see it)")
    say()
    again = lambda s: "  (again)" if s.get("revisit") and s["kind"] == "click" else ""  # noqa: E731
    width = max(len(s["to"] + again(s)) for s in steps)
    for s in steps:
        info = s["agent"]
        cols = [f"{s['step']:>2}", f"-> {s['to'] + again(s):<{width}}", f"{chooser(head, info):<13}"]
        if not hide_dist:
            cols.append(f"{s['dist_after']:.0f} to go")
        if info.get("landmarks") is not None:
            cols.append(f"{info['landmarks'] - 1:>4} found")
        say("  ".join(cols), wait=pause)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log", help="a game_<id>.jsonl trajectory file")
    p.add_argument("--speed", type=float, default=1.0, help="2 = twice as fast as the original run")
    p.add_argument("--max-pause", type=float, default=4.0, help="cap on any single pause, in seconds")
    p.add_argument("--hide-dist", action="store_true", help="don't show the true distance to the target")
    p.add_argument("--compact", action="store_true", help="one line per move, so a whole game fits on one screen")
    p.add_argument("--pace", type=float, help="fixed pause per move in seconds, instead of the original timing")
    args = p.parse_args()

    recs = [json.loads(line) for line in Path(args.log).read_text().splitlines()]
    head, result = recs[0], recs[-1]
    steps = [r for r in recs if r["type"] == "step"]
    if result.get("type") != "result":
        sys.exit("This game did not finish, so there is nothing to replay.")

    # Pause per model call, from the real run's timing.
    per_call = result["wall_time"] / max(result.get("llm_calls") or len(steps), 1)
    pause = min(per_call / args.speed, args.max_pause) if args.pace is None else args.pace

    def say(text: str = "", wait: float = 0.0):
        if wait:
            time.sleep(wait)
        print(text, flush=True)

    model = head.get("model") or head.get("agent")
    tools = ", ".join(head.get("tools", [])) or "none"
    say(f"[Replay of a logged run: {args.log}]")
    if args.compact:
        compact(head, steps, say, pause, args.hide_dist)
        steps = []  # the lines above are the whole game
    else:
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
