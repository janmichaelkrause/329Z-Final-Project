"""How well does a model know which Wikipedia articles link to a page? One recall call per target, no games.

For each game's target, asks the model for pages that link to it (wikiagent/recall.py, the `recall` component's
question) and compares the answer with the graph:
  named     titles the model listed
  exist     of those, pages in the snapshot (the target itself excluded)
  true      of those, pages that really link to the target
  hit       share of targets with at least one true backlink named
  near      share of targets where some named page is within 2 clicks of the target (a useful waypoint)

  python scripts/probe_recall.py --model openai/gpt-6-luna --splits easy,medium,hard --games dev30
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wikiagent.data import ROOT, load_graph, load_split, parse_games  # noqa: E402
from wikiagent.env import WikiRaceGame  # noqa: E402
from wikiagent.llm import LLMClient  # noqa: E402
from wikiagent.recall import BacklinkRecall  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--splits", default="easy,medium,hard")
    p.add_argument("--games", default="dev30")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=4096, help="raise for models that reason past 4096 tokens")
    p.add_argument("--out", default=str(ROOT / "results" / "recall_probe"))
    args = p.parse_args()
    load_dotenv(ROOT / ".env")
    graph = load_graph()
    recall = BacklinkRecall(LLMClient(args.model, max_tokens=args.max_tokens))
    out = Path(args.out) / (args.model.replace("/", "-") + ".json")
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {(r["split"], r["game_id"]) for r in rows}

    def probe(job):
        split, gid = job
        start, target = load_split(split)[gid]
        game = WikiRaceGame(graph, start, target)
        pages, rec = recall.ask(game, target)
        if rec["cached"]:  # two games can share a target; the first call's record has the counts
            return None
        dists = [game.dist(q) for q in pages]
        return {"split": split, "game_id": gid, "target": rec["page"], "named": rec["named"], "exist": rec["exist"],
                "true": rec["true"], "backlinks": rec["backlinks"], "closest": min(dists) if dists else None,
                "pages": [game.title(q) for q in pages], "cost": rec["cost"]}

    jobs = [(s, g) for s in args.splits.split(",") for g in parse_games(args.games, s) if (s, g) not in done]
    with ThreadPoolExecutor(args.workers) as ex:
        rows += [r for r in ex.map(probe, jobs) if r]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"| {args.model} | split | targets | named | exist | true | precision | hit | near | cost |")
    for split in args.splits.split(","):
        rs = [r for r in rows if r["split"] == split]
        if not rs:
            continue
        n, exist, true = len(rs), sum(r["exist"] for r in rs), sum(r["true"] for r in rs)
        print(f"| | {split} | {n} | {sum(r['named'] for r in rs) / n:.1f} | {exist / n:.1f} | {true / n:.1f} "
              f"| {100 * true / max(exist, 1):.0f}% | {100 * sum(r['true'] > 0 for r in rs) / n:.0f}% "
              f"| {100 * sum(r['closest'] is not None and r['closest'] <= 2 for r in rs) / n:.0f}% "
              f"| ${sum(r['cost'] or 0 for r in rs):.3f} |")


if __name__ == "__main__":
    main()
