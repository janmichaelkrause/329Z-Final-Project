"""How much do the candidate rules change what an agent can see? Graph-only analysis, no LLM calls.

For every (game, page) state an agent visited in the given runs, plus every state on each game's
shortest path, this computes exactly (no sampling) under three rules for which links are shown:

  closest  the benchmark: on pages with more than 50 links, the 50 closest to the target
  random   a fixed random 50 (plus the target if linked)
  all      every link, as on real Wikipedia

  - visible: the chance that at least one shown link gets closer to the target
  - share:   the expected share of shown links that get closer (a random click's chance of progress)

  python scripts/analyze_leak.py results/bare_openai-gpt-6-luna_rlow_s0 results/bare_openai-gpt-6-luna_rlow_random50_s0
"""

import argparse
import json
import sys
from collections import defaultdict
from math import lgamma, exp
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wikiagent.data import load_graph, load_split  # noqa: E402

K = 50


def log_comb(n: int, k: int) -> float:
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def p_any_shown(n: int, g: int, k: int = K) -> float:
    """Chance that a uniform random k of n links include at least one of g good links."""
    if g == 0:
        return 0.0
    if n <= k or n - g < k:
        return 1.0
    return 1.0 - exp(log_comb(n - g, k) - log_comb(n, k))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    args = p.parse_args()

    graph = load_graph()
    rp, ci = graph.row_ptr, graph.col_indices
    t2i = {t: int(i) for i, t in graph.id_to_title.items()}

    states: dict[tuple[str, int], set[int]] = defaultdict(set)   # visited by agents
    for run in args.runs:
        for log in Path(run).glob("*/game_*.jsonl"):
            recs = [json.loads(line) for line in log.read_text().splitlines()]
            key = (recs[0]["split"], recs[0]["game_id"])
            for s in recs:
                if s["type"] == "step" and s["from"] in t2i:
                    states[key].add(t2i[s["from"]])

    rows = []
    for (split, gid), pages in sorted(states.items()):
        start, target = load_split(split)[gid]
        sp = graph.get_shortest_path_arrays(target)
        dist, pred = sp["dist_matrix"][0], sp["predecessors"]
        path, node = [], start
        while node != -9999 and node != target:
            path.append(node)
            node = int(pred[0, node])
        for kind, ps in (("visited", pages), ("shortest path", set(path))):
            for page in ps:
                d = dist[page]
                if not np.isfinite(d) or d == 0:
                    continue
                nb = np.unique(ci[rp[page]:rp[page + 1]])
                n, g = len(nb), int((dist[nb] < d).sum())
                has_target = bool((nb == target).any())
                rows.append({
                    "kind": kind, "split": split, "dist": int(d), "n": n, "g": g,
                    "closest_visible": float(g > 0), "closest_share": min(g, K) / min(n, K),
                    "random_visible": 1.0 if has_target else p_any_shown(n, g), "random_share": g / n,
                    "all_visible": float(g > 0), "all_share": g / n,
                })

    def bucket(d):
        return "4+" if d >= 4 else str(d)

    print("| states | distance | n | median links | P(progress link visible): closest / random / all "
          "| share of shown links that make progress: closest / random / all |")
    print("|---|---|---|---|---|---|")
    for kind in ("visited", "shortest path"):
        for b in ("1", "2", "3", "4+", "all"):
            rs = [r for r in rows if r["kind"] == kind and (b == "all" or bucket(r["dist"]) == b)]
            if not rs:
                continue
            m = lambda k: 100 * np.mean([r[k] for r in rs])  # noqa: E731
            print(f"| {kind} | {b} | {len(rs)} | {np.median([r['n'] for r in rs]):.0f} | "
                  f"{m('closest_visible'):.0f}% / {m('random_visible'):.0f}% / {m('all_visible'):.0f}% | "
                  f"{m('closest_share'):.1f}% / {m('random_share'):.1f}% / {m('all_share'):.1f}% |")


if __name__ == "__main__":
    main()
