"""WikiRace game with backtracking, built on the LLM-WikiRace graph.

We do not use the benchmark's WikiRaceEngine directly because it has no backtrack
action and recomputes a full BFS on every step. Link selection is copied from
WikiRaceEngine._get_choices so the candidate lists match the benchmark:

    If a page has more than `max_choices` links, the benchmark keeps the `max_choices`
    links with the SHORTEST true distance to the target and shuffles them. So the
    candidate list itself leaks oracle distance information whenever a page has
    more than 50 links. We keep this behavior for comparability with the paper,
    and note it in the report.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

import numpy as np


class InvalidAction(ValueError):
    """Raised for an illegal click index or backtrack target. Does not consume a move."""


@dataclass(frozen=True)
class Candidate:
    index: int
    title: str
    page_id: int


@dataclass
class Move:
    step: int
    kind: str  # "click" or "backtrack"
    from_id: int
    to_id: int
    revisit: bool
    dist_before: float
    dist_after: float


@dataclass
class WikiRaceGame:
    graph: object  # LLM_wikirace.data_utils.WikiGraph
    start_id: int
    target_id: int
    max_steps: int = 30
    max_choices: int = 50
    seed: int = 0
    game_id: int | None = None
    split: str | None = None

    current_id: int = field(init=False)
    path_ids: list[int] = field(init=False)
    moves: list[Move] = field(init=False)
    visit_counts: Counter = field(init=False)  # arrivals by any move (used for [visited] markers)
    click_visits: Counter = field(init=False)  # arrivals by click only, start counts once (used for loops)
    backtracked_from: list[int] = field(init=False)
    status: str = field(init=False)
    fail_reason: str | None = field(init=False)

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        # Distance from every page to the target (one reverse BFS per game). Oracle info:
        # used for candidate selection (as in the benchmark) and for logging, never shown to agents.
        sp = self.graph.get_shortest_path_arrays(self.target_id)
        self._dist = sp["dist_matrix"][0]
        self._predecessors = sp["predecessors"]
        self._choice_cache: dict[int, list[Candidate]] = {}
        self.current_id = self.start_id
        self.path_ids = [self.start_id]
        self.moves = []
        self.visit_counts = Counter({self.start_id: 1})
        self.click_visits = Counter({self.start_id: 1})
        self.backtracked_from = []
        self.status = "in progress"
        self.fail_reason = None

    # ------------------------------------------------------------------ info
    def title(self, page_id: int) -> str:
        return self.graph.get_node_title(int(page_id))

    @property
    def current_title(self) -> str:
        return self.title(self.current_id)

    @property
    def target_title(self) -> str:
        return self.title(self.target_id)

    @property
    def path_titles(self) -> list[str]:
        return [self.title(p) for p in self.path_ids]

    @property
    def steps(self) -> int:
        return len(self.moves)

    @property
    def steps_left(self) -> int:
        return self.max_steps - self.steps

    @property
    def done(self) -> bool:
        return self.status != "in progress"

    @property
    def revisits(self) -> int:
        """Clicks onto an already-visited page. Backtracks always land on a visited page, so they don't count."""
        return sum(m.revisit for m in self.moves if m.kind == "click")

    @property
    def max_click_visits(self) -> int:
        return max(self.click_visits.values())

    @property
    def best_dist(self) -> float:
        """Closest the agent has been to the target (true distance)."""
        return min([self.dist(self.start_id)] + [m.dist_after for m in self.moves])

    @property
    def best_dist_step(self) -> int:
        """Move at which best_dist was first reached (0 = the start page)."""
        best = self.best_dist
        if self.dist(self.start_id) == best:
            return 0
        return next(m.step for m in self.moves if m.dist_after == best)

    @property
    def last_move_was_backtrack(self) -> bool:
        return bool(self.moves) and self.moves[-1].kind == "backtrack"

    def dist(self, page_id: int) -> float:
        """True shortest-path distance to the target (oracle, for logging only)."""
        return float(self._dist[int(page_id)])

    @property
    def shortest_path_len(self) -> int:
        return int(self.dist(self.start_id))

    def shortest_path_titles(self) -> list[str]:
        path, node = [], self.start_id
        while node != -9999:
            path.append(self.title(node))
            node = int(self._predecessors[0, node])
        return path

    def candidates(self, page_id: int | None = None) -> list[Candidate]:
        """Links shown to the agent on a page (at most max_choices, benchmark selection rule)."""
        page_id = self.current_id if page_id is None else int(page_id)
        if page_id not in self._choice_cache:
            neighbors = [int(n) for n in self.graph.get_children(page_id)]
            if len(neighbors) > self.max_choices:
                neighbors = sorted(neighbors, key=lambda n: self._dist[n])[: self.max_choices]
                self.rng.shuffle(neighbors)
            seen, cands = set(), []
            for n in neighbors:
                t = self.title(n)
                if t is None or t in seen:
                    continue
                seen.add(t)
                cands.append(Candidate(len(cands), t, n))
            self._choice_cache[page_id] = cands
        return self._choice_cache[page_id]

    def backtrack_options(self) -> list[str]:
        """Earlier pages on the path the agent may jump back to (most recent first)."""
        out, seen = [], {self.current_id}
        for p in reversed(self.path_ids):
            if p not in seen:
                seen.add(p)
                out.append(self.title(p))
        return out

    # --------------------------------------------------------------- actions
    def click(self, index: int) -> Move:
        cands = self.candidates()
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(cands):
            raise InvalidAction(f"Link index {index} is out of range 0..{len(cands) - 1}.")
        return self._move("click", cands[int(index)].page_id)

    def click_title(self, title: str) -> Move:
        for c in self.candidates():
            if c.title == title:
                return self._move("click", c.page_id)
        raise InvalidAction(f"'{title}' is not a link on the current page.")

    def backtrack(self, title: str) -> Move:
        """Jump back to a page visited earlier. Costs one move, like a click."""
        for p in reversed(self.path_ids):
            if p != self.current_id and self.title(p) == title:
                self.backtracked_from.append(self.current_id)
                return self._move("backtrack", p)
        raise InvalidAction(f"Cannot backtrack to '{title}': not an earlier page on your path.")

    def _move(self, kind: str, to_id: int) -> Move:
        if self.done:
            raise InvalidAction("Game is over.")
        move = Move(
            step=self.steps + 1,
            kind=kind,
            from_id=self.current_id,
            to_id=to_id,
            revisit=self.visit_counts[to_id] > 0,
            dist_before=self.dist(self.current_id),
            dist_after=self.dist(to_id),
        )
        self.moves.append(move)
        self.current_id = to_id
        self.path_ids.append(to_id)
        self.visit_counts[to_id] += 1
        if kind == "click":
            self.click_visits[to_id] += 1
        if to_id == self.target_id:
            self.status = "completed"
        elif self.steps >= self.max_steps:
            self.status = "failed"
            self.fail_reason = "step_limit"
        return move

    def fail(self, reason: str) -> None:
        self.status = "failed"
        self.fail_reason = reason
