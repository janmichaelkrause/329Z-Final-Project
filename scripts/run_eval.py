"""Evaluate one agent configuration on benchmark games.

Examples:
  python scripts/run_eval.py --agent greedy --splits medium,hard
  python scripts/run_eval.py --agent bare --model openai/gpt-6-luna --splits hard --games 0-4
  python scripts/run_eval.py --agent tool --model openai/gpt-6-luna --tools memory,backtrack,rank --workers 4
  python scripts/run_eval.py --agent tool --model openai/gpt-6-luna --tools all,plan --workers 4
  python scripts/run_eval.py --agent tool --model openai/gpt-6-luna --tools all,-lookahead   # ablation
  python scripts/run_eval.py --agent bare --model openai/gpt-6-luna --choice-rule random     # no distance leak
  python scripts/run_eval.py --agent human --player jan --splits hard --games 5,13,18   # human baseline
"""

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wikiagent.agents import AGENTS, build_agent  # noqa: E402
from wikiagent.data import ROOT, load_graph, parse_games  # noqa: E402
from wikiagent.metrics import summarize  # noqa: E402
from wikiagent.runner import config_conflict, run_many  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=AGENTS, required=True)
    p.add_argument("--model", help="LLM name, e.g. openai/gpt-6-luna (OpenRouter), gpt-4o-mini, or claude-*")
    p.add_argument("--provider", choices=["openrouter", "openai", "anthropic"],
                   help="default: inferred from model name ('vendor/model' -> openrouter)")
    p.add_argument("--reasoning-effort", help="OpenRouter reasoning effort (default: $WIKIAGENT_REASONING_EFFORT "
                   "or low; 'none' to omit)")
    p.add_argument("--tools", default="all", help="tool agent components: all (= memory,backtrack,rank,read,"
                   "lookahead), none, or a comma list. Add opt-in components (plan, vplan, hubs, backlinks, "
                   "notes, find, landmarks, frontier, autoexpand, recall) with e.g. all,hubs; drop one for ablations with all,-lookahead")
    p.add_argument("--player", help="human agent: player name, used in the run name")
    p.add_argument("--embedder", default="sbert", help="sbert | openai | hash")
    p.add_argument("--policy", help="greedy agent: sim (most similar link, default), hub (link with the most "
                   "links), or hybrid:TAU (hub until a link's similarity reaches TAU, then sim). landmark agent's "
                   "move when no landmark is linked: hub (default), sim, or lmsim (most similar to the target or "
                   "the biggest landmarks)")
    p.add_argument("--queries", type=int, help="backward-search lookups per move, for the landmark agent and the "
                   "tool agent's autoexpand/recall (default 6; 0: only the target's own backlinks)")
    p.add_argument("--search", choices=["bfs", "dive"], help="order of that backward search: bfs (closest landmark "
                   "first, default) or dive (alternate closest and deepest; expansions list only new pages)")
    p.add_argument("--previews", type=int, default=0, help="forward previews per move for the same agents: pages linked "
                   "from the current page, opened to see whether they link to a landmark (default 0)")
    p.add_argument("--autopilot", action="store_true", help="tool agent with autoexpand/recall: follow known routes "
                   "without an LLM call")
    p.add_argument("--bridges", type=int, default=0, help="guide agent: the LLM proposes up to this many pages the "
                   "target belongs to; each is opened once and becomes a landmark if it links to one (default 0)")
    p.add_argument("--aim", action="store_true", help="guide agent: the LLM also picks which landmarks to look up")
    p.add_argument("--no-revisit", action="store_true", help="guide agent: when the LLM names only visited pages, "
                   "take the script's rule (least-visited link, then the biggest)")
    p.add_argument("--recall", action="store_true", help="landmark and guide agents: backlinks recalled by "
                   "--model, not looked up (the standard game, without What links here)")
    p.add_argument("--splits", default="medium,hard")
    p.add_argument("--games", default="dev30", help="dev30 (fixed subset), all, 0-9, or 1,5,7")
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--max-choices", type=int, default=50)
    p.add_argument("--choice-rule", choices=["closest", "random", "all"], default="closest",
                   help="which links pages with more than --max-choices links show: the benchmark's closest-to-"
                   "target rule (leaks distance information), a fixed random sample (no leak, but hides links), "
                   "or all links (no leak, nothing hidden; ignores --max-choices)")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--run-name", help="default: built from agent, model and tools")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()
    load_dotenv(ROOT / ".env")

    agent = build_agent(args.agent, model=args.model, provider=args.provider, tools=args.tools,
                        embedder=args.embedder, temperature=args.temperature,
                        max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort, seed=args.seed,
                        player=args.player, policy=args.policy, queries=args.queries, recall=args.recall, search=args.search, previews=args.previews,
                        autopilot=args.autopilot, bridges=args.bridges, aim=args.aim,
                        no_revisit=args.no_revisit)
    human = args.agent == "human"
    if human and args.workers != 1:
        print("Human player: running games one at a time.")
        args.workers = 1
    cfg = {**agent.config(), "max_steps": args.max_steps, "max_choices": args.max_choices,
           "seed": args.seed, "games": args.games}
    if args.choice_rule != "closest":  # only recorded when not the default, so older runs still resume
        cfg["choice_rule"] = args.choice_rule
    if args.max_tokens != 4096:  # reasoning models can spend all of 4096 on reasoning and return no answer
        cfg["max_tokens"] = args.max_tokens

    effort = getattr(getattr(agent, "llm", None), "reasoning_effort", None)
    name = args.run_name or "_".join(
        x for x in [args.agent, (args.model or "").replace("/", "-"),
                    f"r{effort}" if effort else "",
                    args.tools.replace(",", "+") if args.agent == "tool" else "",
                    args.embedder if args.agent == "greedy" else "",
                    args.policy.replace(":", "") if args.policy and args.policy != {"greedy": "sim", "landmark": "hub"}.get(args.agent, args.policy) else "",
                    "recall" if args.recall else "",
                    (args.search or "dive") if args.agent == "guide" else args.search if args.search not in (None, "bfs") else "",
                    f"p{args.previews}" if args.previews else "",
                    "auto" if args.autopilot else "",
                    f"b{args.bridges}" if args.bridges else "",
                    "aim" if args.aim else "",
                    "norev" if args.no_revisit else "",
                    f"q{args.queries}" if args.queries not in (None, 6) else "",
                    (args.player or "anonymous") if human else "",
                    {"closest": "", "all": "alllinks"}.get(args.choice_rule, f"{args.choice_rule}{args.max_choices}"),
                    f"s{args.seed}"] if x)
    run_dir = Path(args.out) / name
    conflict = config_conflict(run_dir, cfg)
    if conflict and not args.no_resume:
        diff = "\n".join(f"  {k}: {a!r} -> {b!r}" for k, a, b in ((k, *v) for k, v in conflict.items()))
        sys.exit(f"{run_dir} was written with different settings:\n{diff}\n"
                 "Use --run-name for a new folder, or --no-resume to overwrite it.")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    print("Loading graph...")
    graph = load_graph()
    games = {s: parse_games(args.games, s) for s in args.splits.split(",")}
    results = run_many(agent, graph, games, run_dir, workers=args.workers, resume=not args.no_resume,
                       progress=not human, max_steps=args.max_steps, max_choices=args.max_choices, seed=args.seed,
                       choice_rule=args.choice_rule)

    if hasattr(agent, "embedder") and agent.embedder is not None:
        agent.embedder.save_cache()
    for split in games:
        s = summarize([r for r in results if r["split"] == split], cfg.get("model"))
        print(f"{split}: n={s['n']} success={s['success']:.0%} loop/dead_end/limit/err="
              f"{s['fail_loop']}/{s['fail_dead_end']}/{s['fail_step_limit']}/{s['fail_error']}")
    print(f"Logs in {run_dir}. Run scripts/summarize.py for the full table.")


if __name__ == "__main__":
    main()
