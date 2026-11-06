"""Information tools available to the agent. None of these consume a move."""

from __future__ import annotations

import re
from functools import lru_cache

from .embeddings import Embedder
from .env import WikiRaceGame


def memory_summary(game: WikiRaceGame) -> str:
    """Explicit state the bare benchmark prompt lacks: revisit counts and known dead ends."""
    lines = []
    # Count click arrivals only, so a deliberate backtrack does not make a page look like a loop.
    repeated = [(game.title(p), c) for p, c in game.click_visits.items() if c > 1]
    if repeated:
        lines.append("Pages visited more than once: " + ", ".join(f"{t} (x{c})" for t, c in repeated))
    if game.backtracked_from:
        dead = list(dict.fromkeys(game.title(p) for p in game.backtracked_from))
        lines.append("Pages you backtracked away from (treat as dead ends): " + ", ".join(dead))
    if game.click_visits[game.current_id] > 1 and not game.last_move_was_backtrack:
        lines.append(
            f"WARNING: you have been on '{game.current_title}' before. You may be looping; choose a different route."
        )
    return "\n".join(lines) if lines else "No revisits so far."


def rank_links(game: WikiRaceGame, embedder: Embedder, top_k: int = 10) -> list[tuple[int, str, float]]:
    """Links on the current page sorted by embedding similarity of the title to the target title."""
    cands = game.candidates()
    sims = embedder.similarity(game.target_title, [c.title for c in cands])
    order = sorted(range(len(cands)), key=lambda i: -sims[i])[:top_k]
    return [(cands[i].index, cands[i].title, float(sims[i])) for i in order]


def lookahead(game: WikiRaceGame, index: int, max_titles: int = 50) -> list[str]:
    """Titles of the links on candidate page `index`, without moving there."""
    cands = game.candidates()
    if not 0 <= index < len(cands):
        raise ValueError(f"Link index {index} is out of range 0..{len(cands) - 1}.")
    return [c.title for c in game.candidates(cands[index].page_id)][:max_titles]


@lru_cache(maxsize=4096)
def read_page(title: str, max_chars: int = 1500) -> str:
    """Plain-text intro of a live Wikipedia article.

    Note: the benchmark graph is a fixed snapshot with titles and links only, so this reads
    the current live article. Text and links may differ slightly from the snapshot.
    """
    import requests

    resp = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "exintro": 1,
            "redirects": 1,
            "titles": title,
            "format": "json",
        },
        headers={"User-Agent": "cs329z-wikirace-agent/0.1 (Stanford course project)"},
        timeout=15,
    )
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})
    text = next(iter(pages.values()), {}).get("extract") or ""
    text = re.sub(r"\n{2,}", "\n", text).strip()
    if not text:
        return f"(No text found for '{title}'.)"
    return text[:max_chars] + ("..." if len(text) > max_chars else "")
