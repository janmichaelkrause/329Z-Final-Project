"""The main agent: an LLM that calls tools before committing to each move.

Components (each can be switched off for ablations via `tools`):
    memory     visit counts, [visited] markers on links, dead-end list, loop warning
    backtrack  `backtrack(page)` action: jump back to an earlier page (costs one move)
    rank       `rank_links()`: links sorted by embedding similarity to the target
    read       `read_page()`: short text excerpt of the current or a linked article
    lookahead  `lookahead(index)`: preview a linked page's links before clicking

Opt-in components (add them to "all", e.g. `--tools all,hubs`; "all" keeps meaning the five above):
    plan       `set_plan(route)`: a route of bridging pages that persists across moves. The agent
               must plan before its first move, and must replan once the plan has not reached a
               new waypoint in PLAN_STALE moves.
    vplan      verified, advisory planning: like plan, but set_plan checks every hop of the route
               against the graph (does page A link to page B? does the page exist?) and reports
               it, and a stale plan only triggers a suggestion to replan, not a block. Motivated
               by the plan run, where forced replans and unchecked topic-hierarchy routes kept
               pulling the agent back to pages it had already tried.
    hubs       each link shows how many links that page has, with a "zoom out, then zoom in" rule.
               Motivated by scripts/analyze_moves.py: far from the target, the biggest hub on a
               page is a progress move more often than the LLM's own pick, but LLMs ignore it.
    backlinks  `what_links_here(page)`: pages that link to a page (Wikipedia's "What links here"),
               the target by default, and a [links to target] tag on such links. Gives target-side
               landmarks, and lets the agent chain backwards from the target.
    notes      `write_notes(text)`: a scratchpad shown at every move. Each move starts a fresh
               conversation, so without it the agent forgets its own strategy. After a backtrack
               or revisit the agent is asked to update its notes (reflection).
    find       Ctrl-F: `find_on_page(text)` searches all links on the current page, not just the
               (at most 50) shown ones, and `go_to(title)` follows any of them (one move). Matters
               with choice_rule="random", where a link the agent knows about may not be shown.
    landmarks  backward search the agent drives (includes find; replaces backlinks): pages that
               link to the target start as landmarks 1 click from the target; what_links_here on a
               landmark adds the pages it shows as landmarks one click further out, with the route.
               The observation lists known landmarks, landmarks linked from the current page (even
               if not shown), and the known route when standing on one. Motivated by the backlinks
               runs: without the distance leak, backlinks still improved progress far from the
               target, but the agent forgot what it had looked up and kept re-asking about the target.
    frontier   landmarks with bookkeeping for the search (includes landmarks): what_links_here always
               shows up to 50 pages, the observation lists the landmarks not yet expanded (closest to
               the target first), and asking about an already expanded landmark is answered without
               using up one of the move's tool calls. Motivated by the landmarks runs: in lost hard
               games, 79% of what_links_here calls repeated a page already asked about (each move
               starts a fresh conversation), most asked for only 10-20 pages, and the agent ended with
               a median of 12 landmarks vs 313 for the no-LLM script (LandmarkSearchAgent).
    autoexpand the script does the backward search, the LLM moves forward (includes landmarks): before
               each move, the landmarks closest to the target are expanded automatically, exactly as in
               LandmarkSearchAgent (up to 6, stopping once the current page links to a landmark), and
               what_links_here is not offered. The observation lists the biggest landmarks, so the
               agent can head for their area. Tests whether the LLM's forward choices beat the script's
               "click the biggest page" rule when both get the same backward search.
               Options of autoexpand (constructor arguments, not components): `search` ("dive": a better
               order for the backward search), `previews` (a forward search: pages linked from the current
               page are opened to see whether they link to a landmark, so the two searches meet in the
               middle) and `autopilot` (known routes are followed without an LLM call; the LLM only chooses
               moves when no landmark is in reach). See LandmarkSearchAgent.
    recall     autoexpand without "What links here" (includes autoexpand): the backward search asks the LLM
               itself which articles link to a page (wikiagent/recall.py), so the agent uses nothing beyond
               the standard game. Recalled links can be wrong, so routes are checked one step ahead: for
               every landmark linked from the current page, the agent looks at that page's links (as the
               lookahead tool does, free) and drops the landmark, with every landmark routed through it, if
               its next step is not a real link. Tests how much of the backlink lookup the model's own
               knowledge replaces.

Each move starts a fresh, short conversation (the memory and plan components carry state
across moves), so cost per move stays roughly constant over long games.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..embeddings import Embedder
from ..env import InvalidAction, WikiRaceGame, norm_title
from ..llm import LLMClient
from ..recall import BacklinkRecall
from .. import tools as T
from .base import Agent
from .baselines import parse_choice

ALL_TOOLS = ("memory", "backtrack", "rank", "read", "lookahead")  # "all": the proposal's agent
OPTIONAL_TOOLS = ("plan", "vplan", "hubs", "backlinks", "notes", "find", "landmarks", "frontier", "autoexpand",
                  "recall")
KNOWN_TOOLS = ALL_TOOLS + OPTIONAL_TOOLS
LANDMARK_TOOLS = ("landmarks", "frontier", "autoexpand", "recall")  # each turns on the landmark search
AUTO_EXPANSIONS = 6      # autoexpand: landmarks expanded per move, as in LandmarkSearchAgent
FRONTIER_LISTED = 20     # frontier: unexpanded landmarks listed in the observation
PLAN_STALE = 5  # moves without reaching a new waypoint before a replan is required
MAX_WAYPOINTS = 10
MAX_NOTES_CHARS = 800
LANDMARK_SHOW = 50       # most pages one what_links_here call shows (and so adds as landmarks)
LANDMARKS_LISTED = 20    # landmarks listed in the observation
MOVE_ACTIONS = ("click_link", "go_to", "backtrack")

SYSTEM_PROMPT = """You are playing WikiRace: starting from one Wikipedia article, reach the target article by following links only.

Rules:
- Each click_link{backtrack} costs one move. You have a limited move budget.
- Other tools are free in moves but cost time, so use them when they help you decide.
- Think about how the current topic connects to the target. Broad hub pages (countries, fields of study, major concepts) often bridge distant topics.
{memory_rule}{plan_rule}{extra_rules}
Every turn must end with exactly one move: call click_link{backtrack_or}."""

MEMORY_RULE = "- Avoid revisiting pages. If you are going in circles or stuck on a narrow page, change route{bt_hint}.\n"
PLAN_RULE = (
    "- Plan your route with set_plan: a list of bridging pages from the current page to the target. "
    "A good route often climbs to a broad hub topic, then descends into the target's area. "
    "Follow your plan; pages on it are marked [plan] in the link list. "
    "If it stops making progress, you will be asked to make a new one.\n"
)


VPLAN_RULE = (
    "- Plan your route with set_plan: a list of bridging pages from the current page to the target. "
    "set_plan checks each hop (does one page link directly to the next?) and tells you which hops are verified; "
    "prefer routes made of verified hops. Pages on your plan are marked [plan] in the link list. "
    "The plan is a guide, not a rule: if it stops working, replace it.\n"
)
HUBS_RULE = (
    "- Each link shows how many links that page has. Far from the target, pages with many links (broad hubs: "
    "countries, fields of study, eras, major concepts) are usually the fastest way to get closer. Once you see "
    "links clearly related to the target, switch to the most specific related link.\n"
)
BACKLINKS_RULE = (
    "- what_links_here lists pages that link directly to a page (Wikipedia's \"What links here\"), the target by "
    "default. From any page that links to the target, the target is one click away; such links are marked "
    "[links to target]. You can also ask what links to those pages, to work backwards from the target.\n"
)
FIND_RULE = (
    "- The link list shows at most 50 of the page's links. find_on_page searches all links on the page, and "
    "go_to follows any link on the page by its exact title (one move, like a click).\n"
)
LANDMARKS_RULE = (
    "- Landmarks are pages with a known route to the target. Pages that link to the target start as landmarks. "
    "Call what_links_here on a landmark to find pages one click further out; they become landmarks too. Work "
    "backwards from the target like this until a landmark is linked from where you are (or from a broad page you "
    "can reach), then follow its route. Landmarks linked from your current page are listed even when they are "
    "not among the shown links; reach them with go_to.\n"
)
FRONTIER_RULE = (
    "- what_links_here always shows up to 50 pages, so each landmark needs to be expanded only once. The "
    "observation lists the landmarks you have not expanded yet, closest to the target first; asking about an "
    "already expanded landmark tells you nothing new. While no landmark is linked from your page, expand several "
    "landmarks per move.\n"
)
AUTOEXPAND_RULE = (
    "- Landmarks are pages with a known route to the target. They are found for you automatically before every "
    "move, by working backwards from the target (pages that link to the target, pages that link to those, and so "
    "on). Your job is to reach a page that links to a landmark: head for the area of the landmarks listed (the "
    "biggest ones are the easiest to reach), then follow the route. Landmarks linked from your current page are "
    "listed even when they are not among the shown links; reach them with go_to.\n"
)
PREVIEWS_RULE = (
    "- Some pages linked from your page are opened for you in advance, to see whether they link to a landmark. Those "
    "that do are listed: going to one puts you two clicks from a known route.\n"
)
AUTOPILOT_RULE = (
    "- Whenever a route to the target is known from your page, it is followed for you. So you are only asked to "
    "move when no landmark is in reach yet: pick the link most likely to lead to a page that links to a landmark.\n"
)
RECALL_RULE = (
    "- Landmarks are pages believed to have a route to the target. They are recalled from memory before every "
    "move, by working backwards from the target (pages thought to link to the target, pages thought to link to "
    "those, and so on). Memory can be wrong, so each landmark linked from your page is checked one step ahead, and "
    "landmarks whose route does not exist are removed. Your job is to reach a page that links to a landmark: head for the area of the landmarks listed (the "
    "biggest ones are the easiest to reach), then follow the route. Landmarks linked from your current page are "
    "listed even when they are not among the shown links; reach them with go_to.\n"
)
NOTES_RULE = (
    "- Each move starts with a fresh memory: you only see the path and your notes. Use write_notes to record "
    "your strategy, what failed, and what to try next. New notes replace the old ones.\n"
)

_norm = norm_title  # kept for older imports


def _n_pages(n: int) -> str:
    return f"{n} page links" if n == 1 else f"{n} pages link"


@dataclass
class PlanState:
    route: list[str] = field(default_factory=list)
    next_idx: int = 0        # first waypoint not yet reached
    set_step: int = 0        # move count when the current plan was made
    progress_step: int = 0   # move count when the plan was made or a waypoint last reached
    n_plans: int = 0
    unverified: list[str] = field(default_factory=list)  # vplan: hops without a direct link, "A -> B"

    def update(self, game: WikiRaceGame) -> None:
        """Advance past any upcoming waypoint the agent is now standing on."""
        cur = _norm(game.current_title)
        for i in range(self.next_idx, len(self.route)):
            if _norm(self.route[i]) == cur:
                self.next_idx, self.progress_step = i + 1, game.steps
                return

    def stale_moves(self, game: WikiRaceGame) -> int:
        return game.steps - self.progress_step

    def needs_plan(self, game: WikiRaceGame) -> bool:
        return not self.route or self.stale_moves(game) >= PLAN_STALE

    def upcoming(self) -> set[str]:
        return {_norm(w) for w in self.route[self.next_idx:]}

    def describe(self) -> str:
        parts = [f"{w} (reached)" if i < self.next_idx else (f"[next: {w}]" if i == self.next_idx else w)
                 for i, w in enumerate(self.route)]
        return " -> ".join(parts)


def _tool_specs(enabled: set[str]) -> list[dict]:
    plan_desc = ("Save your route: bridging pages from the current page to the target, in order. "
                 "Replaces any earlier plan. Free.")
    if "vplan" in enabled:
        plan_desc += " Each hop is checked against Wikipedia's links and the result is reported."
    specs = [
        {
            "name": "click_link",
            "description": "Move to the linked page with this index. Costs one move.",
            "parameters": {
                "type": "object",
                "properties": {"index": {"type": "integer", "description": "Index of the link in the list"}},
                "required": ["index"],
            },
        }
    ]
    if "backtrack" in enabled:
        specs.append(
            {
                "name": "backtrack",
                "description": "Jump back to a page you visited earlier in this game. Costs one move. Use it to leave a dead end.",
                "parameters": {
                    "type": "object",
                    "properties": {"page": {"type": "string", "description": "Exact title of an earlier page on your path"}},
                    "required": ["page"],
                },
            }
        )
    if "rank" in enabled:
        specs.append(
            {
                "name": "rank_links",
                "description": "List the links on the current page most similar in meaning to the target title (embedding similarity). Free.",
                "parameters": {
                    "type": "object",
                    "properties": {"top_k": {"type": "integer", "description": "How many links to return (default 10)"}},
                },
            }
        )
    if "read" in enabled:
        specs.append(
            {
                "name": "read_page",
                "description": "Read the opening text of the current article, or of a linked article if you pass its index. Free.",
                "parameters": {
                    "type": "object",
                    "properties": {"index": {"type": "integer", "description": "Optional link index; omit to read the current page"}},
                },
            }
        )
    if "plan" in enabled or "vplan" in enabled:
        specs.append(
            {
                "name": "set_plan",
                "description": plan_desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "route": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Page titles in order, ending with the target",
                        }
                    },
                    "required": ["route"],
                },
            }
        )
    if "find" in enabled:
        specs.append(
            {
                "name": "go_to",
                "description": "Follow any link on the current page by its exact title, even one not in the list. "
                               "Costs one move.",
                "parameters": {
                    "type": "object",
                    "properties": {"title": {"type": "string", "description": "Exact title of a link on this page"}},
                    "required": ["title"],
                },
            }
        )
        specs.append(
            {
                "name": "find_on_page",
                "description": "Search all links on the current page (not just the shown ones) for titles "
                               "containing this text. Free.",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string", "description": "Text to search for in link titles"}},
                    "required": ["text"],
                },
            }
        )
    if "frontier" in enabled:
        specs.append(
            {
                "name": "what_links_here",
                "description": "List up to 50 pages that link directly to a page (Wikipedia's 'What links here'), "
                               "biggest pages first. On a landmark, they become landmarks. Free.",
                "parameters": {
                    "type": "object",
                    "properties": {"page": {"type": "string", "description": "Page title"}},
                    "required": ["page"],
                },
            }
        )
    elif ("backlinks" in enabled or "landmarks" in enabled) and "autoexpand" not in enabled:
        specs.append(
            {
                "name": "what_links_here",
                "description": "List pages that link directly to a page (Wikipedia's 'What links here'), "
                               "biggest pages first. Free.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "page": {"type": "string", "description": "Page title (default: the target)"},
                        "top_k": {"type": "integer", "description": "How many pages to return (default 25)"},
                    },
                },
            }
        )
    if "notes" in enabled:
        specs.append(
            {
                "name": "write_notes",
                "description": "Replace your notes, which are shown to you at every move: strategy, what failed, "
                               "what to try next. Free.",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string", "description": "Your notes (short)"}},
                    "required": ["text"],
                },
            }
        )
    if "lookahead" in enabled:
        specs.append(
            {
                "name": "lookahead",
                "description": "See the links on a linked page without moving there. Free in moves, but adds tokens.",
                "parameters": {
                    "type": "object",
                    "properties": {"index": {"type": "integer", "description": "Index of the link to preview"}},
                    "required": ["index"],
                },
            }
        )
    return specs


class ToolAgent(Agent):
    name = "tool"

    def __init__(
        self,
        llm: LLMClient,
        embedder: Embedder | None = None,
        tools: tuple[str, ...] = ALL_TOOLS,
        max_tool_calls_per_move: int = 6,
        auto_expansions: int = AUTO_EXPANSIONS,
        recall_lookahead: bool = True,
        search: str = "bfs",
        previews: int = 0,
        autopilot: bool = False,
    ):
        unknown = set(tools) - set(KNOWN_TOOLS)
        assert not unknown, f"Unknown tools: {unknown}"
        assert "rank" not in tools or embedder is not None, "rank_links needs an embedder"
        assert not {"plan", "vplan"} <= set(tools), "use either plan or vplan, not both"
        landmark_on = set(LANDMARK_TOOLS) & set(tools)
        assert not ("backlinks" in tools and landmark_on), "landmarks replaces backlinks; use one"
        self.llm = llm
        self.embedder = embedder
        self.enabled = (set(tools) | ({"landmarks", "find"} if landmark_on else set())
                        | ({"autoexpand"} if "recall" in tools else set()))
        assert not {"frontier", "autoexpand"} <= self.enabled, "use either frontier or autoexpand/recall, not both"
        self.recall = BacklinkRecall(llm, LANDMARK_SHOW) if "recall" in tools else None
        # recall: check a linked landmark's next step before going there (False: only on arrival, costing a move)
        self.recall_lookahead = recall_lookahead
        self._dropped_ahead: dict[int, int] = {}
        self.max_tool_calls = max_tool_calls_per_move
        assert search in ("bfs", "dive"), "search must be bfs or dive"
        self.search = search  # autoexpand/recall: the backward search's order, as in LandmarkSearchAgent
        self._n_auto: dict[int, int] = {}
        self._empty: dict[int, set[int]] = {}  # dive: expanded landmarks with no backlinks left to list
        # autoexpand/recall: forward previews per move (pages linked from the current page, opened to see whether
        # they link to a landmark), and whether known routes are followed without asking the LLM
        self.previews, self.autopilot = previews, autopilot
        assert not (previews or autopilot) or "autoexpand" in self.enabled, "previews and autopilot need autoexpand"
        self._seen: dict[int, dict[int, list[int]]] = {}  # previews: page -> its links, per game
        self._n_previews: dict[int, int] = {}
        self.auto_expansions = auto_expansions  # autoexpand/recall: backward lookups per move (0: the target's only)
        self.plan_mode = "forced" if "plan" in self.enabled else ("verified" if "vplan" in self.enabled else None)
        self.specs = _tool_specs(self.enabled)
        # Offered once the info-tool budget is spent. set_plan stays available so a required replan is always
        # possible, and write_notes so the agent can always save what it learned.
        self.action_specs = [s for s in self.specs if s["name"] in MOVE_ACTIONS + ("set_plan", "write_notes")]
        self.move_names = [s["name"] for s in self.specs if s["name"] in MOVE_ACTIONS]
        # Per-game state; one agent instance plays several games in parallel.
        self._plans: dict[int, PlanState] = {}
        self._notes: dict[int, str] = {}
        self._backlinks: dict[int, set[int]] = {}
        self._landmarks: dict[int, dict[int, tuple[int, int | None]]] = {}  # page -> (clicks to target, next page)
        self._expanded: dict[int, dict[int, int]] = {}  # landmark -> move during which its backlinks were added
        self._refuted: dict[int, set[int]] = {}    # recall: landmarks whose route turned out not to exist
        self._recall_log: dict[int, list[dict]] = {}  # recall: the lookups of the move being decided
        bt = "backtrack" in self.enabled
        landmark_rule = ((RECALL_RULE if self.recall else AUTOEXPAND_RULE)
                         + (PREVIEWS_RULE if previews and not autopilot else "") + (AUTOPILOT_RULE if autopilot else "")
                         if "autoexpand" in self.enabled
                         else LANDMARKS_RULE + (FRONTIER_RULE if "frontier" in self.enabled else ""))
        other_moves = "".join(f" or {m}" for m in self.move_names[1:])  # " or backtrack" when find is off
        mem = "memory" in self.enabled
        self.system = SYSTEM_PROMPT.format(
            backtrack=other_moves,
            backtrack_or=other_moves,
            memory_rule=MEMORY_RULE.format(bt_hint=" (backtrack if useful)" if bt else "") if mem else "",
            plan_rule={"forced": PLAN_RULE, "verified": VPLAN_RULE, None: ""}[self.plan_mode],
            extra_rules=("".join(rule for name, rule in (("hubs", HUBS_RULE), ("backlinks", BACKLINKS_RULE),
                                                          ("find", FIND_RULE), ("landmarks", landmark_rule),
                                                          ("notes", NOTES_RULE)) if name in self.enabled)),
        )

    def reset(self, game: WikiRaceGame) -> None:
        self._plans[id(game)] = PlanState()
        self._notes[id(game)] = ""
        self._backlinks.pop(id(game), None)
        self._landmarks.pop(id(game), None)
        self._expanded.pop(id(game), None)
        self._refuted.pop(id(game), None)
        self._recall_log.pop(id(game), None)
        self._n_auto.pop(id(game), None)
        self._empty.pop(id(game), None)
        self._seen.pop(id(game), None)
        self._n_previews.pop(id(game), None)

    def landmarks(self, game: WikiRaceGame) -> dict[int, tuple[int, int | None]]:
        """Known landmarks of a game. Starts with the pages that link to the target (as if the agent had asked)."""
        if id(game) not in self._landmarks:
            lm: dict[int, tuple[int, int | None]] = {game.target_id: (0, None)}
            self._landmarks[id(game)] = lm
            self._expanded[id(game)] = {game.target_id: 0}
            self._add_landmarks(game, game.target_id, self._backlinks_of(game, game.target_id))
        return self._landmarks[id(game)]

    def _backlinks_of(self, game: WikiRaceGame, page: int) -> list[int]:
        """Pages linking to a page: looked up in the graph, or with recall, whatever the LLM remembers."""
        if self.recall is None:
            return game.backlinks(page)
        pages, record = self.recall.ask(game, page)
        self._recall_log.setdefault(id(game), []).append(record)
        return pages

    def _check_route(self, game: WikiRaceGame) -> bool:
        """recall: standing on a landmark whose next step is not a real link, drop it and all routed through it."""
        lm, cur = self.landmarks(game), game.current_id
        if cur not in lm or cur == game.target_id or any(c.page_id == lm[cur][1] for c in game.all_links()):
            return False
        self._refute(game, cur)
        return True

    def _check_linked(self, game: WikiRaceGame) -> int:
        """recall: look ahead at every landmark linked from this page and drop those whose next step is not a
        real link there (what the lookahead tool shows, without spending a move). Returns how many were dropped."""
        lm, n = self.landmarks(game), 0
        for c in game.all_links():
            p = c.page_id
            if p in lm and p != game.target_id and not game.links_to(p, lm[p][1]):
                self._refute(game, p)
                n += 1
        return n

    def _refute(self, game: WikiRaceGame, page: int) -> None:
        lm = self.landmarks(game)
        drop = {page}
        while True:
            more = {q for q, (_, nxt) in lm.items() if nxt in drop and q not in drop}
            if not more:
                break
            drop |= more
        for q in drop:
            del lm[q]
            self._expanded[id(game)].pop(q, None)
        self._refuted.setdefault(id(game), set()).add(page)

    def expanded(self, game: WikiRaceGame) -> dict[int, int]:
        self.landmarks(game)
        return self._expanded[id(game)]

    def frontier(self, game: WikiRaceGame) -> list[int]:
        """Landmarks not yet expanded, closest to the target first, then biggest first (LandmarkSearchAgent's order)."""
        lm, done = self.landmarks(game), self.expanded(game)
        return sorted((p for p in lm if p not in done), key=lambda p: (lm[p][0], -game.out_degree(p)))

    def _expand(self, game: WikiRaceGame, page: int) -> list[int]:
        """Add the (up to 50) biggest pages linking to a landmark as landmarks. Returns the pages shown."""
        back = self._backlinks_of(game, page)
        pages = sorted(back, key=lambda p: -game.out_degree(p))
        lm = self.landmarks(game)
        if self.search == "dive" and page in lm:
            # the 50 biggest pages that are new; pages already known may still get a shorter route
            for q in pages:
                if q in lm and lm[q][0] > lm[page][0] + 1:
                    lm[q] = (lm[page][0] + 1, page)
            pages = [q for q in pages if q not in lm]
        pages = pages[:LANDMARK_SHOW]
        known = len(lm)
        self._add_landmarks(game, page, pages)
        if len(lm) == known:
            self._empty.setdefault(id(game), set()).add(page)
        if page in self.landmarks(game):
            self.expanded(game).setdefault(page, game.steps + 1)  # the move being decided; 0 = the target, from the start
        return pages

    def _auto_expand(self, game: WikiRaceGame) -> int:
        """autoexpand: LandmarkSearchAgent's search for one move: backward lookups, and with `previews` also forward
        previews, taking turns until a landmark is one or two clicks away or both budgets are spent.
        Returns how many landmarks it expanded."""
        lm, n, k = self.landmarks(game), 0, 0
        check = self._check_linked if self.recall and self.recall_lookahead else (lambda game: 0)
        dropped = check(game)
        linked = lambda: any(c.page_id in lm for c in game.all_links())  # noqa: E731
        while not linked() and not self._two_clicks(game):
            step = False
            if n < self.auto_expansions and self._search_once(game):
                n, step = n + 1, True
                dropped += check(game)
                if linked() or self._two_clicks(game):
                    break
            if k < self.previews and self._preview_once(game):
                k, step = k + 1, True
            if not step:
                break
        self._dropped_ahead[id(game)] = dropped
        self._n_previews[id(game)] = k
        return n

    def _search_once(self, game: WikiRaceGame) -> bool:
        """One backward lookup, in LandmarkSearchAgent's order. False when there is nothing left to look up."""
        lm, todo = self.landmarks(game), self.frontier(game)
        if todo:
            k = self._n_auto.get(id(game), 0)
            self._n_auto[id(game)] = k + 1
            if self.search == "dive" and k % 2:  # every other expansion: the deepest landmark, biggest first
                todo = [min(todo, key=lambda p: (-lm[p][0], -game.out_degree(p)))]
            self._expand(game, todo[0])
            return True
        if self.search == "dive":  # next page of an expanded landmark's backlinks, closest first
            empty = self._empty.get(id(game), set())
            again = [p for p in self.expanded(game) if p in lm and p not in empty]
            if again:
                self._expand(game, min(again, key=lambda p: (lm[p][0], -game.out_degree(p))))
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

    def _two_clicks(self, game: WikiRaceGame) -> list[tuple]:
        """Previewed links of this page that link to a landmark, best first: (link, landmark, its clicks to target)."""
        seen = self._seen.get(id(game))
        if not seen:
            return []
        lm, out = self.landmarks(game), []
        for c in game.all_links():
            via = [x for x in seen.get(c.page_id, ()) if x in lm]
            if via:
                best = min(via, key=lambda x: lm[x][0])
                out.append((c, best, lm[best][0]))
        return sorted(out, key=lambda r: (r[2], game.visit_counts[r[0].page_id]))

    def _route_step(self, game: WikiRaceGame) -> tuple[str, str] | None:
        """autopilot: the next page of a known route from here, if any: (title, "route" or "preview")."""
        lm, here = self.landmarks(game), game.current_id
        near = [c for c in game.all_links() if c.page_id in lm and (here not in lm or lm[c.page_id][0] < lm[here][0])]
        if near:
            best = min(near, key=lambda c: (lm[c.page_id][0], game.visit_counts[c.page_id], -game.out_degree(c.page_id)))
            return best.title, "route"
        two = self._two_clicks(game)
        return (two[0][0].title, "preview") if two else None

    def _is_repeat_expansion(self, game: WikiRaceGame, call) -> bool:
        """frontier: what_links_here on an already expanded landmark (answered without using a tool call)."""
        if call.name != "what_links_here" or "frontier" not in self.enabled:
            return False
        page = game.find_page(str(call.args.get("page") or game.target_title))
        return page is not None and page in self.expanded(game)

    def _add_landmarks(self, game: WikiRaceGame, page: int, shown: list[int]) -> None:
        lm = self._landmarks[id(game)]
        if page not in lm:
            return
        d = lm[page][0] + 1
        refuted = self._refuted.get(id(game), ())
        for q in sorted(shown, key=lambda p: -game.out_degree(p))[:LANDMARK_SHOW]:
            if q in refuted:
                continue
            if q not in lm or lm[q][0] > d:
                lm[q] = (d, page)

    def landmark_route(self, game: WikiRaceGame, page: int) -> list[str]:
        lm, route = self.landmarks(game), [game.title(page)]
        while lm[page][1] is not None:
            page = lm[page][1]
            route.append(game.title(page))
        return route

    def backlink_set(self, game: WikiRaceGame) -> set[int]:
        if id(game) not in self._backlinks:
            self._backlinks[id(game)] = set(game.backlinks())
        return self._backlinks[id(game)]

    def needs_plan(self, game: WikiRaceGame) -> bool:
        """Whether a move is blocked until the agent calls set_plan."""
        st = self.plan_state(game)
        if self.plan_mode == "forced":
            return st.needs_plan(game)
        return self.plan_mode == "verified" and not st.route

    def plan_state(self, game: WikiRaceGame) -> PlanState:
        return self._plans.setdefault(id(game), PlanState())

    def config(self) -> dict:
        return {
            "agent": self.name,
            **self.llm.describe(),
            "tools": sorted(self.enabled),
            "embedder": self.embedder.name if self.embedder else None,
            "max_tool_calls_per_move": self.max_tool_calls,
            **({"plan_stale": PLAN_STALE} if self.plan_mode else {}),
            # only recorded when not the default, so older runs still resume
            **({"auto_expansions": self.auto_expansions} if self.auto_expansions != AUTO_EXPANSIONS else {}),
            **({"recall_lookahead": self.recall_lookahead} if self.recall else {}),
            **({"search": self.search} if self.search != "bfs" else {}),
            **({"previews": self.previews} if self.previews else {}),
            **({"autopilot": True} if self.autopilot else {}),
        }

    # ------------------------------------------------------------ prompt
    def observation(self, game: WikiRaceGame) -> str:
        mem = "memory" in self.enabled
        lines = [
            f"Target page: {game.target_title}",
            f"Current page: {game.current_title}",
            f"Moves used: {game.steps} of {game.max_steps} ({game.steps_left} left)",
            f"Path so far: {' -> '.join(game.path_titles)}",
        ]
        if mem:
            lines.append(T.memory_summary(game))
        if "backtrack" in self.enabled and game.backtrack_options():
            lines.append("Pages you can backtrack to: " + ", ".join(game.backtrack_options()))
        upcoming = set()
        if self.plan_mode:
            st = self.plan_state(game)
            st.update(game)
            upcoming = st.upcoming()
            if not st.route:
                lines.append("Your plan: none yet. Call set_plan before your first move.")
            else:
                lines.append(f"Your plan (made at move {st.set_step}, plan #{st.n_plans}): {st.describe()}")
                if self.plan_mode == "verified" and st.unverified:
                    lines.append("Hops without a direct link: " + "; ".join(st.unverified))
                if st.needs_plan(game):
                    if self.plan_mode == "forced":
                        lines.append(f"Your plan has not reached a new waypoint in {st.stale_moves(game)} moves. "
                                     "Call set_plan with a new route before moving (keep parts that still make sense).")
                    else:
                        lines.append(f"Your plan has not reached a new waypoint in {st.stale_moves(game)} moves. "
                                     "Consider a new route with set_plan.")
        if "notes" in self.enabled:
            notes = self._notes.get(id(game), "")
            lines.append(f"Your notes: {notes}" if notes else "Your notes: (none yet)")
            if game.last_move_was_backtrack or (game.moves and game.moves[-1].revisit):
                what = "backtracked" if game.last_move_was_backtrack else "came back to a page you visited before"
                lines.append(f"You just {what}. Before moving, use write_notes: what went wrong, "
                             "and what you will try instead.")
        if "backlinks" in self.enabled:
            back = self.backlink_set(game)
            lines.append(f"{_n_pages(len(back))} to the target (see what_links_here).")
        else:
            back = set()
        lm = self.landmarks(game) if "landmarks" in self.enabled else {}
        if lm:
            fmt = lambda ps: ", ".join(f"{game.title(p)} ({lm[p][0]} from target)" for p in ps)  # noqa: E731
            if "autoexpand" in self.enabled:
                known = sorted((p for p in lm if p != game.target_id), key=lambda p: -game.out_degree(p))
                more = f" and {len(known) - LANDMARKS_LISTED} more" if len(known) > LANDMARKS_LISTED else ""
                how = "recalled from memory, unchecked" if self.recall else "known, found automatically"
                lines.append(f"Landmarks ({len(known)} {how}), biggest first: "
                             f"{fmt(known[:LANDMARKS_LISTED])}{more}")
            elif "frontier" in self.enabled:
                todo, n_done = self.frontier(game), len(self.expanded(game))
                more = f" and {len(todo) - FRONTIER_LISTED} more" if len(todo) > FRONTIER_LISTED else ""
                head = f"Landmarks ({len(lm) - 1} known; {n_done} expanded, the target included)."
                lines.append(head + (f" Not yet expanded, closest to the target first: {fmt(todo[:FRONTIER_LISTED])}{more}"
                                     if todo else " All known landmarks are expanded."))
            else:
                known = sorted((p for p in lm if p != game.target_id), key=lambda p: (lm[p][0], -game.out_degree(p)))
                more = f" and {len(known) - LANDMARKS_LISTED} more" if len(known) > LANDMARKS_LISTED else ""
                lines.append(f"Landmarks ({len(known)} known): {fmt(known[:LANDMARKS_LISTED])}{more}")
            if game.current_id in lm and game.current_id != game.target_id:
                route = self.landmark_route(game, game.current_id)
                what = ("Recalled route to the target (the next step is a real link, the rest is from memory; "
                        if self.recall else "Known route to the target (")
                lines.append(f"You are on a landmark. {what}{len(route) - 1} clicks): " + " -> ".join(route))
            shown_ids = {c.page_id for c in game.candidates()}
            near = sorted((c for c in game.all_links() if c.page_id in lm), key=lambda c: lm[c.page_id][0])
            if near:
                lines.append("Landmarks linked from this page: " + ", ".join(
                    f"{c.title} ({lm[c.page_id][0]} from target{'' if c.page_id in shown_ids else '; not in the list, use go_to'})"
                    for c in near[:10]))
            elif self.previews:
                two = self._two_clicks(game)
                if two:
                    lines.append("Pages linked from here that link to a landmark (so 2 clicks from a known route): "
                                 + ", ".join(
                        f"{c.title} (links to {game.title(x)}, {d} from target"
                        f"{'' if c.page_id in shown_ids else '; not in the list, use go_to'})" for c, x, d in two[:5]))
        hubs = "hubs" in self.enabled
        cands = game.candidates()
        lines.append(f"\nLinks on this page ({len(cands)}):")
        for c in cands:
            tag = f" ({game.out_degree(c.page_id):,} links)" if hubs else ""
            tag += " [visited]" if mem and game.visit_counts[c.page_id] > 0 else ""
            tag += " [plan]" if norm_title(c.title) in upcoming else ""
            tag += " [links to target]" if c.page_id in back else ""
            tag += f" [landmark: {lm[c.page_id][0]} from target]" if c.page_id in lm and c.page_id != game.target_id else ""
            lines.append(f"{c.index}: {c.title}{tag}")
        return "\n".join(lines)

    # ------------------------------------------------------------ tools
    def _set_plan(self, game: WikiRaceGame, args: dict) -> str:
        route = args.get("route")
        if isinstance(route, str):  # tolerate "A -> B -> C"
            route = [p for p in route.replace("→", "->").split("->")]
        if not isinstance(route, list) or not route:
            raise ValueError("set_plan needs a non-empty list of page titles in 'route'.")
        route = [str(w).strip() for w in route if str(w).strip()][:MAX_WAYPOINTS]
        if not route:
            raise ValueError("set_plan needs a non-empty list of page titles in 'route'.")
        report, unverified = "", []
        if self.plan_mode == "verified":
            route, report, unverified = self._verify_route(game, route)
        st = self.plan_state(game)
        st.route, st.next_idx = route, 0
        st.set_step = st.progress_step = game.steps
        st.n_plans += 1
        st.unverified = unverified
        st.update(game)
        return "Plan saved: " + st.describe() + ("\n" + report if report else "")

    def _verify_route(self, game: WikiRaceGame, route: list[str]) -> tuple[list[str], str, list[str]]:
        """Drop titles that are not pages in the snapshot, then check each hop for a direct link.

        Returns the kept route, a report for the agent, and the hops without a direct link ("A -> B").
        """
        known = [w for w in route if game.find_page(w) is not None]
        missing = [w for w in route if game.find_page(w) is None]
        if not known:
            raise ValueError("None of these are pages in this Wikipedia snapshot: " + ", ".join(missing))
        chain = [game.current_title]
        for w in known + [game.target_title]:
            if norm_title(w) != norm_title(chain[-1]):
                chain.append(w)
        lines, unverified = [], []
        for a, b in zip(chain, chain[1:]):
            ok = game.links_to(game.find_page(a), game.find_page(b))
            lines.append(f"{a} -> {b}: {'direct link' if ok else 'no direct link'}")
            if not ok:
                unverified.append(f"{a} -> {b}")
        report = f"Checked hops ({len(lines) - len(unverified)} of {len(lines)} are direct links):\n" + "\n".join(lines)
        if missing:
            report += "\nNot pages in this Wikipedia snapshot (removed): " + ", ".join(missing)
        return known, report, unverified

    def _run_info_tool(self, game: WikiRaceGame, name: str, args: dict) -> str:
        cands = game.candidates()
        if name == "set_plan" and self.plan_mode:
            return self._set_plan(game, args)
        if name == "write_notes" and "notes" in self.enabled:
            text = str(args.get("text", "")).strip()[:MAX_NOTES_CHARS]
            self._notes[id(game)] = text
            return "Notes saved."
        if name == "find_on_page" and "find" in self.enabled:
            text = str(args.get("text", "")).strip().casefold()
            if not text:
                raise ValueError("find_on_page needs some text to search for.")
            hits = [c.title for c in game.all_links() if text in c.title.casefold()]
            shown = {c.title: c.index for c in cands}
            if not hits:
                return f"No links on this page contain '{text}'."
            head = f"1 link contains '{text}'" if len(hits) == 1 else f"{len(hits)} links contain '{text}'"
            return (head + (" (first 25)" if len(hits) > 25 else "") + ":\n"
                    + "\n".join(f"{t}" + (f" (link {shown[t]})" if t in shown else " (use go_to)") for t in hits[:25]))
        if name == "what_links_here" and "autoexpand" in self.enabled:
            raise ValueError("what_links_here is not available: landmarks are found for you automatically.")
        if name == "what_links_here" and "landmarks" in self.enabled:
            frontier = "frontier" in self.enabled
            k = LANDMARK_SHOW if frontier else min(int(args.get("top_k") or 25), LANDMARK_SHOW)
            title = str(args.get("page") or game.target_title)
            page = game.find_page(title)
            if page is None:
                raise ValueError(f"'{title}' is not a page in this Wikipedia snapshot.")
            lm = self.landmarks(game)
            if frontier and page in self.expanded(game):
                todo = self.frontier(game)[:5]
                when = self.expanded(game)[page]
                return (f"{game.title(page)} is already expanded ({'from the start' if when == 0 else f'at move {when}'}): "
                        "the biggest pages linking to it are already landmarks. "
                        + ("Not yet expanded, closest first: " + ", ".join(
                            f"{game.title(p)} ({lm[p][0]} from target)" for p in todo) if todo
                           else "All known landmarks are expanded."))
            back = game.backlinks(page)
            pages = sorted(back, key=lambda p: -game.out_degree(p))[:k]
            if frontier:
                self._expand(game, page)
            else:
                self._add_landmarks(game, page, pages)  # only the pages the agent was shown become landmarks
            here = {c.page_id for c in game.all_links()}
            note = "" if page in lm else " (not a landmark, so these do not become landmarks)"
            return (f"{_n_pages(len(back))} to {game.title(page)}{note}. Biggest first:\n"
                    + "\n".join(f"{game.title(p)} ({game.out_degree(p):,} links)"
                                 + (f" [landmark: {lm[p][0]} from target]" if p in lm else "")
                                 + (" [linked from this page]" if p in here else "") for p in pages))
        if name == "what_links_here" and "backlinks" in self.enabled:
            k = int(args.get("top_k") or 25)
            title = str(args.get("page") or game.target_title)
            page = game.find_page(title)
            if page is None:
                raise ValueError(f"'{title}' is not a page in this Wikipedia snapshot.")
            back = self.backlink_set(game) if page == game.target_id else set(game.backlinks(page))
            pages = sorted(back, key=lambda p: -game.out_degree(p))[:k]
            here = {c.page_id for c in cands}
            return (f"{_n_pages(len(back))} to {game.title(page)}. Biggest first:\n"
                    + "\n".join(f"{game.title(p)} ({game.out_degree(p):,} links)"
                                 + (" [on this page]" if p in here else "") for p in pages))
        if name == "rank_links":
            k = int(args.get("top_k") or 10)
            return "\n".join(f"{i}: {t} (sim {s:.2f})" for i, t, s in T.rank_links(game, self.embedder, k))
        if name == "read_page":
            idx = args.get("index")
            title = game.current_title if idx is None else cands[int(idx)].title
            return f"{title}:\n{T.read_page(title)}"
        if name == "lookahead":
            idx = int(args["index"])
            titles = T.lookahead(game, idx)
            return f"Links on '{cands[idx].title}': " + "; ".join(titles)
        raise ValueError(f"Unknown tool '{name}'")

    def _do_action(self, game: WikiRaceGame, name: str, args: dict) -> str:
        if name == "click_link":
            m = game.click(int(args["index"]))
        elif name == "go_to":
            m = game.follow(str(args["title"]))
        else:
            m = game.backtrack(str(args["page"]))
        return f"{m.kind} -> {game.title(m.to_id)}"

    # ------------------------------------------------------------ main loop
    def act(self, game: WikiRaceGame) -> dict:
        refuted = self._check_route(game) if self.recall else False
        log = self._act(game)
        if self.recall:
            records = self._recall_log.pop(id(game), [])
            asked = [r for r in records if not r["cached"]]
            log["recall"] = [{k: r[k] for k in ("page", "cached", "named", "exist", "true", "backlinks") if k in r}
                             for r in records]
            log["refuted"] = refuted
            log["dropped_ahead"] = self._dropped_ahead.pop(id(game), 0)
            log["recall_calls"] = len(asked)
            log["llm_calls"] += len(asked)
            log["input_tokens"] += sum(r["input_tokens"] for r in asked)
            log["output_tokens"] += sum(r["output_tokens"] for r in asked)
            if any(r["cost"] is not None for r in asked):
                log["cost"] = log.get("cost", 0.0) + sum(r["cost"] or 0.0 for r in asked)
        if self.plan_mode:
            st = self.plan_state(game)
            log["plan"] = {"route": list(st.route), "next": st.next_idx, "n_plans": st.n_plans}
        if "notes" in self.enabled:
            log["notes"] = self._notes.get(id(game), "")
        if "landmarks" in self.enabled:
            log["landmarks"] = len(self.landmarks(game)) - 1
            log["expanded"] = len(self.expanded(game))
        return log

    def _act(self, game: WikiRaceGame) -> dict:
        auto = self._auto_expand(game) if "autoexpand" in self.enabled else None
        log = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "tool_calls": [], "text": []}
        if auto is not None:
            log["auto_expanded"] = auto
        if self.previews:
            log["previews"] = self._n_previews.get(id(game), 0)
        step = self._route_step(game) if self.autopilot else None
        if step:  # a route is known from here: follow it without asking the LLM
            m = game.follow(step[0])
            log["tool_calls"].append({"name": "go_to", "args": {"title": step[0]}, "autopilot": step[1],
                                      "result": f"{m.kind} -> {game.title(m.to_id)}"})
            return log
        messages = [self.llm.user_message(self.observation(game))]
        info_calls = 0
        nudged = False

        while True:
            if log["llm_calls"] >= self.max_tool_calls + 4:
                # Hard stop on runaway loops (e.g. repeated invalid calls): parse whatever text we have.
                choice = parse_choice(" ".join(log["text"]), [c.title for c in game.candidates()])
                game.click(choice)
                log["tool_calls"].append({"name": "click_link", "args": {"index": choice}, "fallback": True})
                return log
            # Once the info-tool budget is used up, only offer move actions.
            specs = self.specs if info_calls < self.max_tool_calls else self.action_specs
            resp = self.llm.chat(self.system, messages, specs)
            log["llm_calls"] += 1
            log["input_tokens"] += resp.input_tokens
            log["output_tokens"] += resp.output_tokens
            if resp.cost is not None:
                log["cost"] = log.get("cost", 0.0) + resp.cost
            if resp.text:
                log["text"].append(resp.text)

            if not resp.tool_calls:
                if nudged:
                    # Fall back to the benchmark's answer parsing on the text.
                    choice = parse_choice(resp.text, [c.title for c in game.candidates()])
                    game.click(choice)
                    log["tool_calls"].append({"name": "click_link", "args": {"index": choice}, "fallback": True})
                    return log
                messages.append(self.llm.assistant_message(resp))
                move = " or ".join(self.move_names)
                if self.needs_plan(game):
                    move = f"set_plan, then {move}"
                messages.append(self.llm.user_message(f"You must make a move now: call {move}."))
                nudged = True
                continue

            results = []
            for call in resp.tool_calls:
                entry = {"name": call.name, "args": call.args}
                try:
                    is_move = call.name in self.move_names
                    if is_move and self.needs_plan(game):
                        raise InvalidAction("You must call set_plan before moving: "
                                            + ("you have no plan yet." if not self.plan_state(game).route
                                               else f"your plan has not reached a new waypoint in "
                                                    f"{self.plan_state(game).stale_moves(game)} moves."))
                    if is_move:
                        entry["result"] = self._do_action(game, call.name, call.args)
                        log["tool_calls"].append(entry)
                        return log  # one move per act(); any later calls in this response are dropped
                    if self._is_repeat_expansion(game, call):
                        entry["repeat"] = True  # answered, but does not use up one of the move's tool calls
                    else:
                        info_calls += 1
                    out = self._run_info_tool(game, call.name, call.args)
                except (InvalidAction, ValueError, KeyError, IndexError, TypeError) as e:
                    out = f"Error: {e}"
                    entry["error"] = True
                except Exception as e:  # e.g. network error in read_page
                    out = f"Tool failed: {type(e).__name__}: {e}"
                    entry["error"] = True
                entry["result"] = out[:300]
                log["tool_calls"].append(entry)
                results.append((call.id, out))

            messages.append(self.llm.assistant_message(resp))
            messages.extend(self.llm.tool_result_messages(results))
