"""Run a grid of models x agent configurations with scripts/run_eval.py, one after another.

Each cell is an ordinary run_eval call, so it gets its own results/<run_name>/ folder, resumes
if interrupted, and refuses to mix settings. --dry-run prints the commands without running them.

  # cross-model: bare prompt vs. full toolset on the full medium and hard splits
  python scripts/sweep.py --models openai/gpt-6-luna,anthropic/claude-haiku-5.5 --configs bare,tool:all --games all

  # ablations on medium: drop one component at a time
  python scripts/sweep.py --models openai/gpt-6-luna --splits medium --games all \\
      --configs tool:all,tool:all,-memory,tool:all,-backtrack,tool:all,-rank,tool:all,-read,tool:all,-lookahead

A config is "bare", "tool:<tools>" (the --tools value), "greedy:<policy>", "landmark[:<forward>]", or "random". In a --configs list,
a piece starting with "-" or naming a tool continues the previous tool config, so
"tool:all,-memory" stays one config.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from wikiagent.agents.tool_agent import KNOWN_TOOLS  # noqa: E402


def split_configs(spec: str) -> list[str]:
    """'bare,tool:all,-memory,tool:all,hubs' -> ['bare', 'tool:all,-memory', 'tool:all,hubs']."""
    out: list[str] = []
    for piece in (p.strip() for p in spec.split(",") if p.strip()):
        continues = piece.startswith("-") or piece in KNOWN_TOOLS or piece in ("all", "none")
        if continues and out and out[-1].startswith("tool:"):
            out[-1] += "," + piece
        else:
            out.append(piece)
    return out


def command(model: str, cfg: str, args) -> list[str]:
    kind, _, value = cfg.partition(":")
    workers = 1 if kind in ("greedy", "random", "landmark") else args.workers  # no API calls; one thread is plenty
    cmd = [sys.executable, str(ROOT / "scripts" / "run_eval.py"), "--agent", kind,
           "--splits", args.splits, "--games", args.games, "--workers", str(workers)]
    if kind in ("bare", "tool"):
        cmd += ["--model", model]
    if kind == "tool":
        cmd += ["--tools", value or "all"]
    if kind in ("greedy", "landmark") and value:
        cmd += ["--policy", value]
    if args.choice_rule != "closest":
        cmd += ["--choice-rule", args.choice_rule]
    if args.reasoning_effort:
        cmd += ["--reasoning-effort", args.reasoning_effort]
    return cmd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="openai/gpt-6-luna", help="comma list of OpenRouter model ids")
    p.add_argument("--configs", default="bare,tool:all", help="comma list: bare, tool:<tools>, greedy:<policy>")
    p.add_argument("--splits", default="medium,hard")
    p.add_argument("--games", default="all")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--choice-rule", default="closest")
    p.add_argument("--reasoning-effort")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cells = []
    for cfg in split_configs(args.configs):
        models = [None] if cfg.startswith(("greedy", "random", "landmark")) else args.models.split(",")
        cells += [command(m, cfg, args) for m in models]
    print(f"{len(cells)} runs:")
    for c in cells:
        print("  " + shlex.join(c[1:]))
    if args.dry_run:
        return
    failed = []
    for i, c in enumerate(cells, 1):
        print(f"\n=== [{i}/{len(cells)}] {shlex.join(c[2:])}", flush=True)
        if subprocess.run(c, cwd=ROOT).returncode != 0:
            failed.append(c)
    if failed:
        print("\nThese runs failed (rerun them; finished games are kept):")
        for c in failed:
            print("  " + shlex.join(c[1:]))
        sys.exit(1)


if __name__ == "__main__":
    main()
