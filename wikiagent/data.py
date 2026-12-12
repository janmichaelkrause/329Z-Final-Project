"""Loading the benchmark's graph snapshot, splits, and our fixed evaluation subsets."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "external" / "LLM-WikiRace-Benchmark"
SUBSET_DIR = ROOT / "data" / "subsets"
EXTRA_SPLIT_DIR = ROOT / "data" / "splits"  # our own splits (scripts/make_split.py)
SPLITS = ("easy", "medium", "hard", "extreme", "extreme2")  # the benchmark's three, then ours (order fixes game seeds)


def wikigraph_path() -> Path:
    env = os.getenv("WIKIGRAPH_PATH")
    return Path(env) if env else BENCH_DIR / "data" / "wikidata"


@lru_cache(maxsize=1)
def load_graph(path: str | None = None):
    """Load the benchmark's WikiGraph (about 550k pages). Cached, since it takes a while."""
    from LLM_wikirace.data_utils import load_wikigraph

    return load_wikigraph(str(path or wikigraph_path()))


@lru_cache(maxsize=None)
def load_split(split: str) -> list[tuple[int, int]]:
    """Return the (start_page_id, target_page_id) pairs of a benchmark split, indexed by game id."""
    assert split in SPLITS, f"split must be one of {SPLITS}"
    csv = BENCH_DIR / "data" / "splits" / f"{split}.csv"
    if not csv.exists() and (EXTRA_SPLIT_DIR / f"{split}.csv").exists():
        csv = EXTRA_SPLIT_DIR / f"{split}.csv"
    elif not csv.exists():  # fall back to wherever the benchmark package was installed from
        from LLM_wikirace.config import DATA_DIR

        csv = Path(DATA_DIR) / "splits" / f"{split}.csv"
    df = pd.read_csv(csv)
    return [(int(a), int(b)) for a, b in df.to_numpy().tolist()]


def load_subset(name: str) -> dict[str, list[int]]:
    """A fixed set of game ids per split, e.g. data/subsets/dev30.json."""
    with open(SUBSET_DIR / f"{name}.json") as f:
        return json.load(f)


def parse_games(spec: str, split: str) -> list[int]:
    """Game id spec: 'all', 'dev30' (subset name), '0-9', or '1,5,7'."""
    n = len(load_split(split))
    if spec == "all":
        return list(range(n))
    if (SUBSET_DIR / f"{spec}.json").exists():
        return load_subset(spec)[split]
    ids: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            ids.extend(range(int(a), int(b) + 1))
        else:
            ids.append(int(part))
    return ids
