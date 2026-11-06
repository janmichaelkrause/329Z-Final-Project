"""Print a results table over runs and save it as CSV.

  python scripts/summarize.py                      # every run under results/
  python scripts/summarize.py results/greedy_sbert_s0 results/bare_gpt-4o-mini_s0
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wikiagent.data import ROOT  # noqa: E402
from wikiagent.metrics import table  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--csv", default=str(ROOT / "results" / "summary.csv"))
    args = p.parse_args()

    res = ROOT / "results"
    runs = [Path(r) for r in args.runs] or sorted(
        d for d in (res.iterdir() if res.exists() else []) if d.is_dir() and d.name != "play")
    if not runs:
        sys.exit("No runs found. Run scripts/run_eval.py first.")
    md, rows = table(runs)
    print(md)
    if rows:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {args.csv}")


if __name__ == "__main__":
    main()
