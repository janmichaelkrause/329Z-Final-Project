"""Backlinks recalled from an LLM's memory instead of looked up in the graph.

"What links here" is information the benchmark's players do not have. This asks the model itself
which articles link to a page, so the backward search needs nothing beyond the standard game.
The answers can be wrong (a named page may not exist, or may not link to the page); agents that
use them must check each step of a route when they get there.

The prompt asks for best guesses. A first version asked only for pages the model was confident
about; for the hard split's obscure targets (villages, genera) it then named almost nothing.
"""

from __future__ import annotations

import re

from .env import WikiRaceGame
from .llm import LLMClient

RECALL_SYSTEM = "You know English Wikipedia and how its articles link to each other. Answer with article titles only."
RECALL_PROMPT = (
    'Think about what the English Wikipedia article "{title}" is about (for example a village, a species or genus, a '
    "person, a company). Then list up to {k} English Wikipedia articles that most likely contain a link to it: "
    "the articles of the things it belongs to (the municipality, district, county and region of a place; the "
    "family, tribe and order of a species; the team, band, field or employer of a person), list and index "
    "articles that would include it, and closely related articles. Give your best guesses even if you are not "
    "sure. One exact article title per line, most likely first. No numbering, no commentary."
)


class BacklinkRecall:
    """Asks the LLM which pages link to a page. One call per page, cached for all games of a run."""

    def __init__(self, llm: LLMClient, max_pages: int = 50):
        self.llm = llm
        self.max_pages = max_pages
        self._cache: dict[int, list[int]] = {}

    def ask(self, game: WikiRaceGame, page: int) -> tuple[list[int], dict]:
        """Pages the model names that exist in the snapshot, and a log record.

        The record's `true` (how many named pages really link to the page) is oracle information,
        logged for analysis and never shown to an agent.
        """
        title = game.title(page)
        if page in self._cache:
            return self._cache[page], {"page": title, "cached": True, "exist": len(self._cache[page])}
        resp = self.llm.chat(RECALL_SYSTEM, [self.llm.user_message(RECALL_PROMPT.format(title=title, k=self.max_pages))])
        names = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"*[]') for line in resp.text.splitlines()]
        names = [n for n in names if n]
        pages = list(dict.fromkeys(p for p in (game.find_page(n) for n in names) if p is not None and p != page))
        pages = pages[: self.max_pages]
        self._cache[page] = pages
        real = set(game.backlinks(page))
        return pages, {"page": title, "cached": False, "named": len(names), "exist": len(pages),
                       "true": sum(p in real for p in pages), "backlinks": len(real),
                       "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens, "cost": resp.cost}
