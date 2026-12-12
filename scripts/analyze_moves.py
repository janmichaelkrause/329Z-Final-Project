"""Move-level analysis of logged runs: how good were the agent's choices, given what it was shown?

For every click in every logged game, this rebuilds the candidate list the agent saw and asks:
  - progress:   did the chosen link get closer to the target (true distance)?
  - base rate:  what share of the shown links were progress moves (a random pick's chance)?
  - top-sim:    would the link most similar to the target title (all-MiniLM-L6-v2) have been progress?
  - top-hub:    would the shown link with the most outgoing links have been progress?
  - leak:       on pages with more than 50 links, the benchmark shows the 50 closest to the target.
                How much higher is the share of progress links in that list than among all links?

Results are broken down by the distance to the target before the move, because what works far
from the target (broad hubs) may differ from what works close to it (similar topics).

  python scripts/analyze_moves.py results/bare_openai-gpt-6-luna_rlow_s0 results/tool_openai-gpt-6-luna_rlow_all_s0
  python scripts/analyze_moves.py --csv results/moves.csv       # every run under results/, per-move rows saved
  python scripts/analyze_moves.py --compare results/tool_*        # one row per run and split, for screening

--compare reports the share of progress moves, overall and at 4+ clicks from the target, with 95%
intervals from a bootstrap over games (moves within a game are not independent, so resampling
moves would make the intervals too narrow). With ~1,400 moves per 60-game run this separates
configurations much better than success rate does.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wikiagent.data import ROOT, load_graph, load_split  # noqa: E402
from wikiagent.embeddings import get_embedder  # noqa: E402
from wikiagent.env import WikiRaceGame  # noqa: E402
from wikiagent.runner import game_seed  # noqa: E402


def dist_bucket(d: float) -> str:
    return "inf" if not np.isfinite(d) else ("4+" if d >= 4 else str(int(d)))


class Analyzer:
    def __init__(self, embedder: str = "sbert"):
        print("Loading graph...", file=sys.stderr)
        self.graph = load_graph()
        self.title_to_id = {t: int(i) for i, t in self.graph.id_to_title.items()}
        self.out_degree = np.diff(self.graph.row_ptr)
        self.embedder = get_embedder(embedder)
        self.games: dict[tuple[str, int, int], WikiRaceGame] = {}

    def game(self, split: str, game_id: int, cfg: dict) -> WikiRaceGame:
        key = (split, game_id, cfg.get("seed", 0), cfg.get("choice_rule", "closest"), cfg.get("max_choices", 50))
        if key not in self.games:
            start, target = load_split(split)[game_id]
            self.games[key] = WikiRaceGame(self.graph, start, target, seed=game_seed(key[2], split, game_id),
                                           choice_rule=key[3], max_choices=key[4])
        return self.games[key]

    def moves(self, log: Path, cfg: dict) -> list[dict]:
        recs = [json.loads(line) for line in log.read_text().splitlines()]
        head = recs[0]
        g = self.game(head["split"], head["game_id"], cfg)
        rows = []
        for s in (r for r in recs if r["type"] == "step" and r["kind"] == "click"):
            src = self.title_to_id.get(s["from"])
            if src is None:
                continue
            d = g.dist(src)
            cands = g.candidates(src)
            if not cands or not np.isfinite(d):
                continue
            cd = np.array([g.dist(c.page_id) for c in cands])
            deg = np.array([self.out_degree[c.page_id] for c in cands])
            sims = self.embedder.similarity(g.target_title, [c.title for c in cands])
            chosen = next((i for i, c in enumerate(cands) if c.title == s["to"]), None)
            if chosen is None:
                continue
            all_nb = self.graph.get_children(src)
            all_d = g._dist[all_nb]
            rows.append({
                "split": head["split"], "game_id": head["game_id"], "step": s["step"],
                "dist": d, "bucket": dist_bucket(d),
                "progress": bool(cd[chosen] < d),
                "base_rate": float(np.mean(cd < d)),
                "top_sim_progress": bool(cd[int(np.argmax(sims))] < d),
                "top_hub_progress": bool(cd[int(np.argmax(deg))] < d),
                "chose_top_sim": chosen == int(np.argmax(sims)),
                "sim_rank": int((sims > sims[chosen]).sum()) + 1,
                "chosen_degree": int(deg[chosen]),
                "median_cand_degree": float(np.median(deg)),
                "truncated": len(all_nb) > g.max_choices,
                "base_rate_all_links": float(np.mean(all_d < d)),
            })
        return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    m = lambda k: float(np.mean([r[k] for r in rows]))  # noqa: E731
    trunc = [r for r in rows if r["truncated"]]
    return {
        "n": n,
        "progress": m("progress"),
        "base_rate": m("base_rate"),
        "top_sim": m("top_sim_progress"),
        "top_hub": m("top_hub_progress"),
        "follows_top_sim": m("chose_top_sim"),
        "chosen_deg_vs_median": float(np.median([r["chosen_degree"] / max(r["median_cand_degree"], 1) for r in rows])),
        "leak_shown": float(np.mean([r["base_rate"] for r in trunc])) if trunc else None,
        "leak_all": float(np.mean([r["base_rate_all_links"] for r in trunc])) if trunc else None,
        "truncated_share": len(trunc) / n,
    }


def bootstrap_share(rows: list[dict], key: str = "progress", n_boot: int = 2000, seed: int = 0):
    """Share of rows with `key` true, and a 95% interval from resampling whole games."""
    if not rows:
        return None, None, None
    by_game = defaultdict(list)
    for r in rows:
        by_game[(r["split"], r["game_id"])].append(bool(r[key]))
    hits = np.array([sum(v) for v in by_game.values()], dtype=float)
    tots = np.array([len(v) for v in by_game.values()], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(hits), size=(n_boot, len(hits)))
    boots = hits[idx].sum(1) / tots[idx].sum(1)
    return hits.sum() / tots.sum(), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def compare_table(per_run: dict[str, list[dict]]) -> str:
    head = ["run", "split", "games", "moves", "progress (95% CI)", "progress at 4+ (95% CI)", "random at 4+"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for run, rows in per_run.items():
        for split in ("easy", "medium", "hard"):
            rs = [r for r in rows if r["split"] == split]
            if not rs:
                continue
            far = [r for r in rs if r["bucket"] == "4+"]
            cells = []
            for sub in (rs, far):
                m, lo, hi = bootstrap_share(sub)
                cells.append("n/a" if m is None else f"{100 * m:.1f}% ({100 * lo:.1f}-{100 * hi:.1f})")
            base = f"{100 * np.mean([r['base_rate'] for r in far]):.1f}%" if far else "n/a"
            n_games = len({r["game_id"] for r in rs})
            out.append(f"| {run} | {split} | {n_games} | {len(rs)} | {cells[0]} | {cells[1]} | {base} |")
    return "\n".join(out)


def fmt_table(groups: dict[str, list[dict]]) -> str:
    head = ["group", "moves", "agent progress", "random (base rate)", "top-sim", "top-hub", "follows top-sim",
            "chosen/median degree", "trunc. pages", "good links shown vs all (trunc.)"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    pct = lambda v: "n/a" if v is None else f"{100 * v:.0f}%"  # noqa: E731
    for name, rows in groups.items():
        s = summarize(rows)
        if not s["n"]:
            continue
        out.append("| " + " | ".join([
            name, str(s["n"]), pct(s["progress"]), pct(s["base_rate"]), pct(s["top_sim"]), pct(s["top_hub"]),
            pct(s["follows_top_sim"]), f"{s['chosen_deg_vs_median']:.1f}x", pct(s["truncated_share"]),
            f"{pct(s['leak_shown'])} vs {pct(s['leak_all'])}",
        ]) + " |")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--embedder", default="sbert")
    p.add_argument("--csv", help="save one row per move here")
    p.add_argument("--compare", action="store_true", help="only print one row per run and split")
    args = p.parse_args()

    res = ROOT / "results"
    runs = [Path(r) for r in args.runs] or sorted(
        d for d in res.iterdir() if d.is_dir() and (d / "config.json").exists() and "readbroken" not in d.name)
    an = Analyzer(args.embedder)
    all_rows, per_run = [], {}
    for run in runs:
        cfg = json.loads((run / "config.json").read_text())
        if cfg.get("agent") == "random":
            continue
        rows = []
        for log in sorted(run.glob("*/game_*.jsonl")):
            rows += [{"run": run.name, **r} for r in an.moves(log, cfg)]
        all_rows += rows
        per_run[run.name] = rows
        if args.compare:
            continue
        groups = {"all": rows}
        for split in ("easy", "medium", "hard"):
            if any(r["split"] == split for r in rows):
                groups[split] = [r for r in rows if r["split"] == split]
        for b in ("1", "2", "3", "4+"):
            groups[f"dist {b}"] = [r for r in rows if r["bucket"] == b]
        print(f"\n## {run.name}\n\n{fmt_table(groups)}")
    an.embedder.save_cache()
    if args.compare:
        print(compare_table(per_run))

    if args.csv and all_rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nSaved {len(all_rows)} moves to {args.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
