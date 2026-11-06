"""Information tools available to the agent. None of these consume a move."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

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


# --------------------------------------------------------------- read_page
# Wikipedia's API rate-limits clients aggressively, especially ones without an identifying
# User-Agent. In the first full tool-agent run, 44% of read_page calls failed with HTTP 429.
# So: identify ourselves, send at most one request every MIN_INTERVAL seconds across all game
# threads, retry 429/5xx with backoff (honoring Retry-After), and cache texts on disk so every
# run sees the same text and repeated pages cost no requests.

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "cs329z-wikirace-agent/0.2 (Stanford CS329Z course project; https://github.com/janmichaelkrause/329Z-Final-Project)"
MIN_INTERVAL = 0.5   # seconds between requests, shared by all threads
MAX_ATTEMPTS = 5
TEXT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "wiki_text"

_rate_lock = threading.Lock()
_last_request = 0.0
_mem_cache: dict[str, str] = {}


def _cache_path(title: str) -> Path:
    return TEXT_CACHE_DIR / (hashlib.sha1(title.encode()).hexdigest() + ".json")


def _cache_get(title: str) -> str | None:
    if title in _mem_cache:
        return _mem_cache[title]
    f = _cache_path(title)
    if f.exists():
        try:
            text = json.loads(f.read_text())["text"]
        except (OSError, ValueError, KeyError):
            return None
        _mem_cache[title] = text
        return text
    return None


def _cache_put(title: str, text: str) -> None:
    _mem_cache[title] = text
    TEXT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f = _cache_path(title)
    tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps({"title": title, "text": text}))
    os.replace(tmp, f)  # atomic, safe with several threads


def _throttle() -> None:
    global _last_request
    with _rate_lock:
        wait = _last_request + MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()


def _fetch_intro(title: str) -> str:
    import requests

    params = {"action": "query", "prop": "extracts", "explaintext": 1, "exintro": 1,
              "redirects": 1, "titles": title, "format": "json"}
    for attempt in range(MAX_ATTEMPTS):
        _throttle()
        resp = requests.get(WIKI_API, params=params, headers={"User-Agent": USER_AGENT}, timeout=15)
        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt == MAX_ATTEMPTS - 1:
                resp.raise_for_status()
            retry_after = resp.headers.get("Retry-After", "")
            delay = float(retry_after) if retry_after.isdigit() else 2.0 * 2 ** attempt
            time.sleep(min(delay, 30.0))
            continue
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        return next(iter(pages.values()), {}).get("extract") or ""
    raise RuntimeError("unreachable")


def read_page(title: str, max_chars: int = 1500) -> str:
    """Plain-text intro of a live Wikipedia article (cached on disk).

    Note: the benchmark graph is a fixed snapshot with titles and links only, so this reads
    the current live article. Text and links may differ slightly from the snapshot.
    """
    text = _cache_get(title)
    if text is None:
        text = re.sub(r"\n{2,}", "\n", _fetch_intro(title)).strip()
        _cache_put(title, text)  # also caches "no text", so missing pages aren't refetched
    if not text:
        return f"(No text found for '{title}'.)"
    return text[:max_chars] + ("..." if len(text) > max_chars else "")
