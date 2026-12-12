"""Make a harder game split than the benchmark's: shortest paths of 9 and 10 clicks.

The benchmark's splits are easy (3-4 clicks), medium (5-6) and hard (7-8), and the final agent solves
98-100% of each. This samples new games the same way the splits are structured: half at each of two
path lengths, every game with its own target and its own start. Targets are drawn uniformly at random;
for each, a start is drawn uniformly from the pages exactly that many clicks away that have at least
--min-links links. Without that rule most long games start on a page with a single link (a first version
had 42 of 100 games start on the same one-link page), so the length came from a dead end, not a distance.

  python scripts/make_split.py --name extreme --lengths 9,10 --per-length 50
writes data/splits/extreme.csv, which wikiagent.data.load_split reads like the benchmark's splits.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wikiagent.data import ROOT, load_graph, load_split  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="extreme")
    p.add_argument("--lengths", default="9,10")
    p.add_argument("--per-length", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-links", type=int, default=10, help="fewest links a start page may have")
    args = p.parse_args()
    graph = load_graph()
    rng = random.Random(args.seed)
    pages = sorted(int(i) for i, t in graph.id_to_title.items() if t)  # page ids are sparse: most ids are not pages
    lengths = [int(x) for x in args.lengths.split(",")]
    want = {k: args.per_length for k in lengths}
    ours = [p.stem for p in (ROOT / "data" / "splits").glob("*.csv") if p.stem != args.name]  # e.g. extreme
    used = {t for s in ("easy", "medium", "hard", *ours) for _, t in load_split(s)}  # no target of another split
    games: dict[int, list[tuple[int, int]]] = {k: [] for k in lengths}
    tried = 0
    starts: set[int] = {s for name in ours for s, _ in load_split(name)}  # nor a start of one of ours
    while any(want.values()):
        target = rng.choice(pages)
        tried += 1
        if target in used:
            continue
        if tried % 100 == 0:
            print(f"  {tried} targets sampled, still need {dict(want)}", flush=True)
        dist = graph.get_shortest_path_arrays(target)["dist_matrix"][0]
        for k in [k for k in lengths if want[k]]:
            far = np.flatnonzero(dist == k)
            far = [int(s) for s in far if int(s) not in starts and graph.get_node_title(int(s))
                   and graph.row_ptr[s + 1] - graph.row_ptr[s] >= args.min_links]
            if far:
                games[k].append((rng.choice(far), target))
                want[k] -= 1
                used.add(target)
                starts.add(games[k][-1][0])
                break  # one game per target
    rows = [g for k in lengths for g in games[k]]
    out = ROOT / "data" / "splits" / f"{args.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start", "target"])
        w.writerows(rows)
    print(f"{len(rows)} games ({', '.join(f'{len(games[k])} at {k} clicks' for k in lengths)}) from {tried} "
          f"sampled targets -> {out}")


if __name__ == "__main__":
    main()
