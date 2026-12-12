"""Baselines: random walk, embedding-greedy with loop avoidance, and bare benchmark prompting."""

from __future__ import annotations

import math
import random
import re

from ..embeddings import Embedder
from ..env import WikiRaceGame
from ..llm import LLMClient
from .base import Agent


class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def act(self, game: WikiRaceGame) -> dict:
        i = self.rng.randrange(len(game.candidates()))
        game.click(i)
        return {"choice": i}


GREEDY_POLICIES = ("sim", "hub", "hybrid")


class GreedyEmbeddingAgent(Agent):
    """No-LLM greedy policies. Clicks the target whenever it is shown; otherwise:

    sim     the link whose title is most similar to the target (Ebrahimi et al., 2025)
    hub     the link to the page with the most links
    hybrid  "zoom out, then zoom in": the biggest hub until some link's similarity to the target
            reaches `tau`, then the most similar link. Humans navigate this way (West & Leskovec,
            2012), and scripts/analyze_moves.py shows hubs win far from the target, similarity near it.

    Loop avoidance: prefer links not yet visited; if every link was visited, take the
    least-visited one, breaking ties by the policy's score.
    """

    name = "greedy"

    def __init__(self, embedder: Embedder, loop_avoidance: bool = True, policy: str = "sim", tau: float = 0.5):
        assert policy in GREEDY_POLICIES, f"policy must be one of {GREEDY_POLICIES}"
        self.embedder = embedder
        self.loop_avoidance = loop_avoidance
        self.policy = policy
        self.tau = tau

    def act(self, game: WikiRaceGame) -> dict:
        cands = game.candidates()
        for c in cands:
            if c.page_id == game.target_id:
                game.click(c.index)
                return {"choice": c.index, "reason": "target in links"}
        sims = self.embedder.similarity(game.target_title, [c.title for c in cands])
        visits = [game.visit_counts[c.page_id] if self.loop_avoidance else 0 for c in cands]
        mode = self.policy
        if mode == "hybrid":
            fresh = [s for s, v in zip(sims, visits) if v == min(visits)]
            mode = "sim" if max(fresh) >= self.tau else "hub"
        score = sims if mode == "sim" else [math.log1p(game.out_degree(c.page_id)) for c in cands]
        best = min(range(len(cands)), key=lambda i: (visits[i], -score[i]))
        game.click(best)
        return {"choice": best, "similarity": round(float(sims[best]), 4), "mode": mode}

    def config(self) -> dict:
        cfg = {"agent": self.name, "embedder": self.embedder.name, "loop_avoidance": self.loop_avoidance}
        if self.policy != "sim":  # only recorded when not the default, so older runs still resume
            cfg["policy"] = self.policy
            if self.policy == "hybrid":
                cfg["tau"] = self.tau
        return cfg


class LandmarkSearchAgent(Agent):
    """No-LLM control for the tool agent's `landmarks` component: the same information, scripted.

    Pages that link to the target start as landmarks 1 click away. Each move it may look up
    "what links here" for up to `queries_per_move` landmarks (closest to the target first, biggest
    pages first; at most 50 results each, like the tool), stopping as soon as the current page links
    to a landmark. Then it follows the link to the closest landmark on the page (any link, like
    go_to), and otherwise clicks the shown, least-visited link with the most links (to reach broad
    pages that are more likely to link to a landmark). If the LLM agent with `landmarks` does no
    better than this, the gain comes from the information, not from the LLM's judgment.

    `forward` sets the rule used when no landmark is linked (least-visited links first in every case):
        hub    the link with the most links (default)
        sim    the link most similar to the target title (embedding similarity, like greedy)
        lmsim  the link most similar to the target or to any of the 20 biggest known landmarks: heads
               for the landmarks' area, the non-LLM version of what the autoexpand tool agent is asked to do

    `search` sets which landmark is expanded next and what an expansion lists:
        bfs    the closest to the target, biggest first; an expansion lists a page's 50 biggest backlinks (default)
        dive   alternates the closest landmark with the deepest one (biggest first in both), and an expansion
               lists the 50 biggest backlinks that are not landmarks yet. Closest-first spends most of a game's
               lookups inside clusters of near-identical pages around the target (villages of one district that
               all link to each other); diving gets out to broad pages that the forward walk can reach.
               When every landmark is expanded, it goes back to expanded ones that still have unlisted
               backlinks (closest first), like turning to the next page of "What links here".

    `previews_per_move` adds a forward search, so the two searches can meet in the middle: each move the script
    may also open up to that many pages linked from the current page (biggest first; like the lookahead tool, but
    seeing every link) and check whether one of them links to a landmark. If so, it goes there. Backward lookups
    and forward previews alternate until there is contact or both budgets are spent.

    `recall` (a wikiagent.recall.BacklinkRecall) swaps the backlink lookup for the LLM's memory, as in the tool
    agent's `recall` component: the LLM is only an index here, and the script does all the navigation. Recalled
    links can be wrong, so a landmark linked from the current page is dropped (with every landmark routed through
    it) when its next step is not a real link on that page.
    """

    name = "landmark"
    SHOW = 50
    FORWARD = ("hub", "sim", "lmsim")
    SEARCH = ("bfs", "dive")
    INTERLEAVE = True   # previews take turns with backward lookups (False: only after the lookups are spent)
    ANCHORS = 20

    def __init__(self, queries_per_move: int = 6, forward: str = "hub", embedder: Embedder | None = None,
                 recall=None, search: str = "bfs", previews_per_move: int = 0):
        assert forward in self.FORWARD, f"forward must be one of {self.FORWARD}"
        assert forward == "hub" or embedder is not None, f"forward={forward} needs an embedder"
        self.queries = queries_per_move
        self.forward = forward
        self.embedder = embedder
        assert search in self.SEARCH, f"search must be one of {self.SEARCH}"
        self.search = search
        self.recall = recall
        self.previews = previews_per_move
        self._seen: dict[int, dict[int, list[int]]] = {}  # previews: page -> its links, per game
        self._count: dict[int, int] = {}                # dive: expansions made so far (the target's not counted)
        self._empty: dict[int, set[int]] = {}           # dive: expanded pages with no backlinks left to list
        self._state: dict[int, tuple[dict[int, int], set[int]]] = {}  # per game: landmark -> clicks, expanded
        self._next: dict[int, dict[int, int]] = {}      # recall: landmark -> the next page on its route
        self._refuted: dict[int, set[int]] = {}         # recall: landmarks whose route did not exist
        self._usage: dict[int, list[dict]] = {}         # recall: the lookups of the move being decided

    def reset(self, game: WikiRaceGame) -> None:
        lm = {game.target_id: 0}
        self._state[id(game)] = (lm, set())
        self._next[id(game)], self._refuted[id(game)], self._usage[id(game)] = {}, set(), []
        self._count[id(game)] = 0
        self._seen[id(game)] = {}
        self._empty[id(game)] = set()
        self._expand(game, game.target_id)

    def _expand(self, game: WikiRaceGame, page: int) -> None:
        lm, done = self._state[id(game)]
        done.add(page)
        known = len(lm)
        d = lm[page] + 1
        if self.recall is None:
            back = game.backlinks(page)
        else:
            back, record = self.recall.ask(game, page)
            self._usage[id(game)].append(record)
        ranked = sorted(back, key=lambda p: -game.out_degree(p))
        if self.search == "dive":  # the 50 biggest new pages; pages already known may still get a shorter route
            ranked = [q for q in ranked if q not in lm][: self.SHOW] + [q for q in ranked if q in lm]
        else:
            ranked = ranked[: self.SHOW]
        for q in ranked:
            if q in self._refuted[id(game)]:
                continue
            if q not in lm or lm[q] > d:
                lm[q] = d
                self._next[id(game)][q] = page
        if len(lm) == known:
            self._empty[id(game)].add(page)

    def _pick(self, game: WikiRaceGame, todo: list[int]) -> int:
        """The landmark to expand next."""
        lm = self._state[id(game)][0]
        n = self._count[id(game)]
        self._count[id(game)] = n + 1
        if self.search == "dive" and n % 2:
            return min(todo, key=lambda p: (-lm[p], -game.out_degree(p)))
        return min(todo, key=lambda p: (lm[p], -game.out_degree(p)))

    def _search_once(self, game: WikiRaceGame) -> bool:
        """One backward lookup. False when there is nothing left to look up."""
        lm, done = self._state[id(game)]
        todo = [p for p in lm if p not in done]
        if todo:
            self._expand(game, self._pick(game, todo))
            return True
        if self.search == "dive":  # next page of an expanded landmark's backlinks, closest first
            again = [p for p in done if p in lm and p not in self._empty[id(game)]]
            if again:
                self._expand(game, min(again, key=lambda p: (lm[p], -game.out_degree(p))))
                return True
        return False

    def _preview_once(self, game: WikiRaceGame) -> bool:
        """One forward preview: open the biggest linked page not previewed yet and remember its links."""
        seen = self._seen.setdefault(id(game), {})
        pool = [c for c in game.all_links() if c.page_id not in seen and c.page_id != game.current_id]
        if not pool:
            return False
        c = min(pool, key=lambda c: (game.visit_counts[c.page_id], -game.out_degree(c.page_id)))
        seen[c.page_id] = [x.page_id for x in game.all_links(c.page_id)]
        return True

    def _two_clicks(self, game: WikiRaceGame):
        """A previewed link of this page that links to a landmark: (link, the landmark's clicks to the target)."""
        seen = self._seen.get(id(game))
        if not seen:
            return None
        lm, best = self._state[id(game)][0], None
        for c in game.all_links():
            links = seen.get(c.page_id)
            if links is None:
                continue
            d = min((lm[x] for x in links if x in lm), default=None)
            if d is not None and (best is None or (d, game.visit_counts[c.page_id]) < (best[1], game.visit_counts[best[0].page_id])):
                best = (c, d)
        return best

    def _drop_false(self, game: WikiRaceGame) -> None:
        """recall: drop the current page and every linked landmark whose next step is not a real link there."""
        lm, done = self._state[id(game)]
        nxt = self._next[id(game)]
        pages = [game.current_id] + [c.page_id for c in game.all_links()]
        for p in pages:
            if p not in lm or p == game.target_id or game.links_to(p, nxt[p]):
                continue
            drop = {p}
            while True:
                more = {q for q, n in nxt.items() if n in drop and q not in drop}
                if not more:
                    break
                drop |= more
            for q in drop:
                lm.pop(q, None), nxt.pop(q, None), done.discard(q)
            self._refuted[id(game)].add(p)

    def act(self, game: WikiRaceGame) -> dict:
        if id(game) not in self._state:
            self.reset(game)
        lm, done = self._state[id(game)]

        def linked():
            if self.recall is not None:
                self._drop_false(game)
            here = game.current_id
            return [c for c in game.all_links() if c.page_id in lm and (here not in lm or lm[c.page_id] < lm[here])] \
                if self.recall is not None else [c for c in game.all_links() if c.page_id in lm]

        queries = previews = 0
        while not linked() and not self._two_clicks(game):
            step = False
            if queries < self.queries and self._search_once(game):
                queries, step = queries + 1, True
                if linked() or self._two_clicks(game):
                    break
                if not self.INTERLEAVE:
                    continue
            if previews < self.previews and self._preview_once(game):
                previews, step = previews + 1, True
            if not step:
                break
        near = linked()
        usage = self._usage_log(game)
        counts = {"queries": queries, **({"previews": previews} if self.previews else {})}
        if near:
            best = min(near, key=lambda c: (lm[c.page_id], game.visit_counts[c.page_id], -game.out_degree(c.page_id)))
            game.follow(best.title)
            return {**counts, "mode": "landmark", "landmark_dist": lm[best.page_id], "landmarks": len(lm), **usage}
        two = self._two_clicks(game)
        if two:
            game.follow(two[0].title)
            return {**counts, "mode": "preview", "landmark_dist": two[1], "landmarks": len(lm), **usage}
        i, mode = self._explore(game)
        game.click(i)
        return {**counts, "mode": mode, "landmarks": len(lm), **usage}

    def _explore(self, game: WikiRaceGame) -> tuple[int, str]:
        """The move when no landmark is in reach: (index of a shown link, name of the rule used)."""
        lm = self._state[id(game)][0]
        cands = game.candidates()
        titles = [c.title for c in cands]
        if self.forward == "hub":
            score = [game.out_degree(c.page_id) for c in cands]
        elif self.forward == "sim":
            score = list(self.embedder.similarity(game.target_title, titles))
        else:
            biggest = sorted((p for p in lm if p != game.target_id), key=lambda p: -game.out_degree(p))[: self.ANCHORS]
            anchors = [game.target_title] + [game.title(p) for p in biggest]
            score = list((self.embedder.embed(titles) @ self.embedder.embed(anchors).T).max(axis=1))
        i = min(range(len(cands)), key=lambda i: (game.visit_counts[cands[i].page_id], -score[i]))
        return cands[i].index, self.forward

    def _usage_log(self, game: WikiRaceGame) -> dict:
        """recall: tokens and cost of this move's lookups, in the fields the runner sums up."""
        if self.recall is None:
            return {}
        asked = [r for r in self._usage[id(game)] if not r["cached"]]
        self._usage[id(game)] = []
        out = {"llm_calls": len(asked), "input_tokens": sum(r["input_tokens"] for r in asked),
               "output_tokens": sum(r["output_tokens"] for r in asked),
               "recall": [{k: r[k] for k in ("page", "named", "exist", "true", "backlinks")} for r in asked]}
        if any(r["cost"] is not None for r in asked):
            out["cost"] = sum(r["cost"] or 0.0 for r in asked)
        return out

    def config(self) -> dict:
        cfg = {"agent": self.name, "queries_per_move": self.queries}
        if self.forward != "hub":  # only recorded when not the default, so older runs still resume
            cfg.update(forward=self.forward, embedder=self.embedder.name)
        if self.recall is not None:
            cfg.update(backlinks="recall", **self.recall.llm.describe())
        if self.search != "bfs":
            cfg["search"] = self.search
        if self.previews:
            cfg["previews_per_move"] = self.previews
        return cfg


class BareLLMAgent(Agent):
    """The benchmark's own prompt and answer parsing, one LLM call per move, no tools."""

    name = "bare"

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def act(self, game: WikiRaceGame) -> dict:
        from LLM_wikirace.prompts import get_wikigame_prompt_message

        cands = game.candidates()
        titles = [c.title for c in cands]
        msgs = get_wikigame_prompt_message(game.current_title, game.target_title, titles, game.path_titles)
        system = msgs[0]["content"]
        resp = self.llm.chat(system, msgs[1:])
        choice = parse_choice(resp.text, titles)
        game.click(choice)
        return {
            "choice": choice,
            "text": resp.text,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "cost": resp.cost,
            "llm_calls": 1,
        }

    def config(self) -> dict:
        return {"agent": self.name, **self.llm.describe()}


def parse_choice(answer: str, titles: list[str]) -> int:
    """Same rule as the benchmark: last valid number, else last mentioned title, else 0."""
    for num in reversed(re.findall(r"\b\d+\b", answer)):
        if 0 <= int(num) < len(titles):
            return int(num)
    mentioned = sorted((t for t in titles if t in answer), key=answer.index)
    return titles.index(mentioned[-1]) if mentioned else 0
