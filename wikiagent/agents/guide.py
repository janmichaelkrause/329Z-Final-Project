"""Meet in the middle: code does the searching, the LLM only says which way to go.

What the earlier agents showed (see the README's results):
  - A backward search from the target makes the game solvable; LLMs run that search badly, code runs it well.
  - What the LLM adds is forward navigation, and it matters most when lookups are scarce.
  - Once a route is known, following it needs no judgment.

So GuideAgent is LandmarkSearchAgent with one rule swapped for the LLM. Each move:
  1. Code searches backwards from the target (`queries_per_move` lookups, `search` order).
  2. If a landmark is linked from the current page, code follows the route. No LLM call.
  3. Otherwise the LLM is asked once: which links most likely lead towards the landmarks, best first?
     Code previews those pages in that order (`previews_per_move`) and goes to the first one that links
     to a landmark; if none does, it clicks the LLM's first choice.

One short LLM call per move at most, and none on moves where the route is known.

`recall` plays the standard game: no "What links here". The backward search asks the LLM which pages link
to a page (wikiagent/recall.py) instead of looking it up. Recalled links can be wrong, so code checks a
landmark's next step one link ahead (what the lookahead tool shows) before trusting it, and drops it, with
every landmark routed through it, if the link is not there. See LandmarkSearchAgent's `recall`.

`aim` lets the LLM also direct the backward search: in the same call it picks which landmarks to look up
next (those whose linking pages it expects to reach from where it stands). Its picks are looked up first, the
rest of the move's lookups follow the usual order.

`bridges` adds the LLM's knowledge to the backward search as well, in a form code can check. Before the first
move the LLM names pages the target belongs to, level by level (a village's district, region and country; a
genus's tribe, family and order): wikiagent/recall.py's question. Those are guesses, so nothing is taken on
trust: code opens each named page once and makes it a landmark only if it really links to a landmark, and
checks the rest again whenever the search finds new landmarks. Asked for exact backlinks, models mostly fail
on obscure targets (scripts/probe_recall.py); but they do know what a thing belongs to, and those pages are
the gateways the backward search otherwise needs many lookups to reach.
"""

from __future__ import annotations

import re

from ..env import WikiRaceGame
from ..llm import LLMClient
from ..recall import BacklinkRecall
from .baselines import LandmarkSearchAgent

GUIDE_SYSTEM = (
    "You are playing WikiRace: reach the target Wikipedia article by following links. A search has worked "
    "backwards from the target and found landmarks: pages with a known route to the target. No landmark is linked "
    "from your current page yet. Choose the links most likely to lead, within a click or two, to a page that "
    "links to one of the landmarks. That is usually a broad page in the landmarks' area (their country, region, "
    "field or era); avoid pages you have already visited. Answer with up to {k} link numbers, best first, "
    "separated by commas, and nothing else."
)
AIM_SYSTEM = (
    "You are playing WikiRace: reach the target Wikipedia article by following links. A search works backwards "
    "from the target and finds landmarks: pages with a known route to the target. Looking up a landmark shows the "
    "pages that link to it, and they become landmarks too. No landmark is linked from your current page yet.\n"
    "1. Choose up to {q} landmarks to look up next, from the list marked L: the ones whose linking pages you are "
    "most likely to reach from where you are (pages about your current page's topic or area, or broad pages).\n"
    "2. Choose the links most likely to lead, within a click or two, to a page that links to a landmark; avoid "
    "pages you have already visited.\n"
    "Answer with exactly two lines and nothing else:\nLOOKUP: up to {q} L numbers, best first\n"
    "LINKS: up to {k} link numbers, best first"
)
LISTED = 20  # landmarks of each kind shown to the LLM


class GuideAgent(LandmarkSearchAgent):
    name = "guide"
    INTERLEAVE = False  # backward lookups first: the LLM is only asked when they did not reach the current page

    def __init__(self, llm: LLMClient, queries_per_move: int = 6, search: str = "dive", previews_per_move: int = 0,
                 choices: int = 5, bridges: int = 0, aim: bool = False, recall: bool = False,
                 no_revisit: bool = False):
        super().__init__(queries_per_move=queries_per_move, search=search, previews_per_move=previews_per_move,
                         recall=BacklinkRecall(llm) if recall else None)
        self.llm = llm
        self.choices = max(choices, previews_per_move)
        self._ranked: dict[int, tuple[int, list[int]]] = {}  # per game: (move number, the LLM's links as page ids)
        self._calls: dict[int, dict] = {}                    # per game: the LLM usage of the move being decided
        self.aim = aim                                        # the LLM also picks which landmarks to look up
        self._offered: dict[int, list[int]] = {}              # aim: the landmarks listed for lookup this move
        self._aimed: dict[int, list[int]] = {}                # aim: the LLM's picks not yet looked up
        self.bridges = bridges                                # most pages the LLM may propose as bridges (0: off)
        self.memory = BacklinkRecall(llm, bridges) if bridges else None
        self._proposed: dict[int, dict[int, list[int]]] = {}  # per game: proposed page -> its links (opened once)
        self.no_revisit = no_revisit  # when the LLM names only visited pages: least-visited, then biggest link

    def reset(self, game: WikiRaceGame) -> None:
        super().reset(game)
        self._ranked.pop(id(game), None)
        self._calls.pop(id(game), None)
        self._proposed.pop(id(game), None)

    def _propose_bridges(self, game: WikiRaceGame) -> dict:
        """Ask once which pages the target belongs to, and open each to see its links. Returns the usage to log."""
        lm = self._state[id(game)][0]
        pages, record = self.memory.ask(game, game.target_id)
        self._proposed[id(game)] = {p: [c.page_id for c in game.all_links(p)] for p in pages if p not in lm}
        linked = self._link_bridges(game)
        usage = {"bridges": {"proposed": len(self._proposed[id(game)]), "linked": linked}}
        if not record["cached"]:
            usage.update(llm_calls=1, input_tokens=record["input_tokens"], output_tokens=record["output_tokens"],
                         cost=record["cost"])
        return usage

    def _link_bridges(self, game: WikiRaceGame) -> int:
        """Proposed pages that really link to a landmark become landmarks, until nothing changes. Returns how many."""
        lm, nxt = self._state[id(game)][0], self._next[id(game)]
        added, changed = 0, True
        while changed:
            changed = False
            for p, links in self._proposed.get(id(game), {}).items():
                via = [x for x in links if x in lm and x != p]
                if not via:
                    continue
                best = min(via, key=lambda x: lm[x])
                if p not in lm or lm[p] > lm[best] + 1:
                    added += p not in lm
                    lm[p], nxt[p], changed = lm[best] + 1, best, True
        return added

    def _search_once(self, game: WikiRaceGame) -> bool:
        found = False
        if self.aim:  # the LLM's picks for this move first (asking it now, once), then the usual order
            lm, done = self._state[id(game)]
            self.ranking(game)
            picks = self._aimed.get(id(game), [])
            while picks and not found:
                p = picks.pop(0)
                if p in lm and p not in done:
                    self._expand(game, p)
                    found = True
        found = found or super()._search_once(game)
        if found and self.bridges:
            self._link_bridges(game)  # new landmarks may be what a proposed page links to
        return found

    def prompt(self, game: WikiRaceGame) -> str:
        lm = self._state[id(game)][0]
        known = [p for p in lm if p != game.target_id]
        fmt = lambda ps: ", ".join(f"{game.title(p)} ({lm[p]} from target)" for p in ps)  # noqa: E731
        biggest = sorted(known, key=lambda p: -game.out_degree(p))[:LISTED]
        closest = sorted((p for p in known if p not in biggest), key=lambda p: (lm[p], -game.out_degree(p)))[:LISTED]
        if self.recall is not None:
            known = [p for p in known if p != game.current_id]
        lines = [
            f"Target page: {game.target_title}",
            f"Current page: {game.current_title}",
            f"Moves used: {game.steps} of {game.max_steps}",
            f"Path so far: {' -> '.join(game.path_titles)}",
            f"Landmarks ({len(known)} known), biggest first: {fmt(biggest)}",
        ]
        if closest:
            lines.append(f"Landmarks closest to the target: {fmt(closest)}")
        if self.aim:
            done = self._state[id(game)][1]
            todo = [p for p in known if p not in done]
            near = sorted(todo, key=lambda p: (lm[p], -game.out_degree(p)))[:LISTED]
            big = sorted((p for p in todo if p not in near), key=lambda p: -game.out_degree(p))[:LISTED]
            self._offered[id(game)] = near + big
            lines.append("\nLandmarks you can look up (what links to them is not known yet):")
            lines += [f"L{i}: {game.title(p)} ({lm[p]} from target)" for i, p in enumerate(near + big)]
        lines.append(f"\nLinks on this page ({len(game.candidates())}):")
        lines += [f"{c.index}: {c.title}{' [visited]' if game.visit_counts[c.page_id] else ''}" for c in game.candidates()]
        return "\n".join(lines)

    def ranking(self, game: WikiRaceGame) -> list[int]:
        """The LLM's choice of links for this move, best first, as page ids. Asked once per move."""
        move, ranked = self._ranked.get(id(game), (-1, []))
        if move == game.steps:
            return ranked
        cands = game.candidates()
        system = (AIM_SYSTEM.format(q=self.queries, k=self.choices) if self.aim and self.queries
                  else GUIDE_SYSTEM.format(k=self.choices))
        resp = self.llm.chat(system, [self.llm.user_message(self.prompt(game))])
        answer = resp.text
        if self.aim:  # "LOOKUP: L3, L7" then "LINKS: 12, 5"
            offered = self._offered.get(id(game), [])
            lookup = re.search(r"LOOKUP\s*:(.*)", answer, re.I)
            nums = [int(n) for n in re.findall(r"\d+", lookup.group(1))] if lookup else []
            self._aimed[id(game)] = list(dict.fromkeys(offered[n] for n in nums if n < len(offered)))[: self.queries]
            links = re.search(r"LINKS\s*:(.*)", answer, re.I)
            answer = links.group(1) if links else re.sub(r"LOOKUP\s*:.*", "", answer, flags=re.I)
        picks = list(dict.fromkeys(int(n) for n in re.findall(r"\d+", answer) if int(n) < len(cands)))[: self.choices]
        ranked = [cands[i].page_id for i in picks]
        self._ranked[id(game)] = (game.steps, ranked)
        self._calls[id(game)] = {"llm_calls": 1, "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens,
                                 "cost": resp.cost, "text": resp.text, "ranked": [cands[i].title for i in picks]}
        return ranked

    def _preview_once(self, game: WikiRaceGame) -> bool:
        seen = self._seen.setdefault(id(game), {})
        for p in self.ranking(game):
            if p not in seen:
                seen[p] = [x.page_id for x in game.all_links(p)]
                return True
        return False

    def _explore(self, game: WikiRaceGame) -> tuple[int, str]:
        cands = game.candidates()
        index = {c.page_id: c.index for c in cands}
        ranked = [p for p in self.ranking(game) if p in index]
        fresh = [p for p in ranked if not game.visit_counts[p]]
        if fresh:  # the LLM's best choice not yet visited
            return index[fresh[0]], "llm"
        if ranked and not self.no_revisit:
            return index[ranked[0]], "llm"  # only visited pages named: its best choice
        i = min(range(len(cands)), key=lambda i: (game.visit_counts[cands[i].page_id], -game.out_degree(cands[i].page_id)))
        return cands[i].index, "hub"  # nothing usable, or no_revisit and only visited pages: the script's rule

    def act(self, game: WikiRaceGame) -> dict:
        if id(game) not in self._state:
            self.reset(game)
        first = self._propose_bridges(game) if self.bridges and id(game) not in self._proposed else {}
        log = super().act(game)  # with recall, it carries the usage of this move's recall lookups
        move = self._calls.pop(id(game), None) or {}
        out = {**log, **first, **move}
        for k in ("llm_calls", "input_tokens", "output_tokens"):
            out[k] = log.get(k, 0) + first.get(k, 0) + move.get(k, 0)
        costs = [u["cost"] for u in (log, first, move) if u.get("cost") is not None]
        out.pop("cost", None)
        if costs:
            out["cost"] = sum(costs)
        return out

    def config(self) -> dict:
        return {**super().config(), "agent": self.name, **self.llm.describe(), "choices": self.choices,
                **({"bridges": self.bridges} if self.bridges else {}), **({"aim": True} if self.aim else {}),
                **({"no_revisit": True} if self.no_revisit else {})}
