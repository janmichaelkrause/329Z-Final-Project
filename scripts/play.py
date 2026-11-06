"""Play a single game and print every move. Good for the demo video and for debugging.

  python scripts/play.py --agent tool --model openai/gpt-6-luna --split hard --game 5
  python scripts/play.py --agent greedy --split medium --game 12
  python scripts/play.py --agent tool --model openai/gpt-6-luna --tools all,plan --split hard --game 5 --show-tools
  python scripts/play.py --agent human --split hard --game 5          # play it yourself
"""

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wikiagent.agents import AGENTS, build_agent  # noqa: E402
from wikiagent.data import ROOT, load_graph  # noqa: E402
from wikiagent.runner import run_game  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=AGENTS, required=True)
    p.add_argument("--model")
    p.add_argument("--provider", choices=["openrouter", "openai", "anthropic"])
    p.add_argument("--reasoning-effort")
    p.add_argument("--player", help="human agent: your name, for the log file")
    p.add_argument("--tools", default="all")
    p.add_argument("--embedder", default="sbert")
    p.add_argument("--split", default="hard")
    p.add_argument("--game", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--show-tools", action="store_true", help="also print each tool call and the model's text")
    args = p.parse_args()
    load_dotenv(ROOT / ".env")

    agent = build_agent(args.agent, model=args.model, provider=args.provider, tools=args.tools,
                        embedder=args.embedder, reasoning_effort=args.reasoning_effort, player=args.player)
    graph = load_graph()
    who = args.agent + (f"-{args.player}" if args.player else "")
    out = ROOT / "results" / "play" / f"{who}_{args.split}_{args.game:03d}.jsonl"
    human = args.agent == "human"
    r = run_game(agent, graph, args.split, args.game, out, max_steps=args.max_steps, verbose=not human)
    if args.show_tools:
        for line in out.read_text().splitlines():
            rec = json.loads(line)
            if rec["type"] != "step":
                continue
            print(f"\nmove {rec['step']}: {rec['from']} -> {rec['to']}")
            for t in rec["agent"].get("text", []):
                print("  model:", t.strip()[:400])
            for c in rec["agent"].get("tool_calls", []):
                print(f"  tool {c['name']}({c['args']}) -> {str(c.get('result', ''))[:150]}")
    if human:
        outcome = "You made it" if r["status"] == "completed" else "Out of luck"
        print(f"\n{outcome}: {r['steps']} moves, {r.get('think_time', 0):.0f}s thinking.")
    shortest = json.loads(out.read_text().splitlines()[0])["shortest_path"]
    print(f"\nShortest possible path ({r['shortest_path_len']} moves): {' -> '.join(shortest)}\nLog: {out}")


if __name__ == "__main__":
    main()
