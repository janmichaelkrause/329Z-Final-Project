"""The main agent: an LLM that calls tools before committing to each move.

Components (each can be switched off for ablations via `tools`):
    memory     visit counts, [visited] markers on links, dead-end list, loop warning
    backtrack  `backtrack(page)` action: jump back to an earlier page (costs one move)
    rank       `rank_links()`: links sorted by embedding similarity to the target
    read       `read_page()`: short text excerpt of the current or a linked article
    lookahead  `lookahead(index)`: preview a linked page's links before clicking

Each move starts a fresh, short conversation (the memory component carries state
across moves), so cost per move stays roughly constant over long games.
"""

from __future__ import annotations

from ..embeddings import Embedder
from ..env import InvalidAction, WikiRaceGame
from ..llm import LLMClient
from .. import tools as T
from .base import Agent
from .baselines import parse_choice

ALL_TOOLS = ("memory", "backtrack", "rank", "read", "lookahead")

SYSTEM_PROMPT = """You are playing WikiRace: starting from one Wikipedia article, reach the target article by following links only.

Rules:
- Each click_link{backtrack} costs one move. You have a limited move budget.
- Other tools are free in moves but cost time, so use them when they help you decide.
- Think about how the current topic connects to the target. Broad hub pages (countries, fields of study, major concepts) often bridge distant topics.
{memory_rule}
Every turn must end with exactly one move: call click_link{backtrack_or}."""

MEMORY_RULE = "- Avoid revisiting pages. If you are going in circles or stuck on a narrow page, change route{bt_hint}.\n"


def _tool_specs(enabled: set[str]) -> list[dict]:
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
    ):
        unknown = set(tools) - set(ALL_TOOLS)
        assert not unknown, f"Unknown tools: {unknown}"
        assert "rank" not in tools or embedder is not None, "rank_links needs an embedder"
        self.llm = llm
        self.embedder = embedder
        self.enabled = set(tools)
        self.max_tool_calls = max_tool_calls_per_move
        self.specs = _tool_specs(self.enabled)
        self.action_specs = [s for s in self.specs if s["name"] in ("click_link", "backtrack")]
        bt = "backtrack" in self.enabled
        mem = "memory" in self.enabled
        self.system = SYSTEM_PROMPT.format(
            backtrack=" or backtrack" if bt else "",
            backtrack_or=" or backtrack" if bt else "",
            memory_rule=MEMORY_RULE.format(bt_hint=" (backtrack if useful)" if bt else "") if mem else "",
        )

    def config(self) -> dict:
        return {
            "agent": self.name,
            **self.llm.describe(),
            "tools": sorted(self.enabled),
            "embedder": self.embedder.name if self.embedder else None,
            "max_tool_calls_per_move": self.max_tool_calls,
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
        cands = game.candidates()
        lines.append(f"\nLinks on this page ({len(cands)}):")
        for c in cands:
            tag = " [visited]" if mem and game.visit_counts[c.page_id] > 0 else ""
            lines.append(f"{c.index}: {c.title}{tag}")
        return "\n".join(lines)

    # ------------------------------------------------------------ tools
    def _run_info_tool(self, game: WikiRaceGame, name: str, args: dict) -> str:
        cands = game.candidates()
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
        else:
            m = game.backtrack(str(args["page"]))
        return f"{m.kind} -> {game.title(m.to_id)}"

    # ------------------------------------------------------------ main loop
    def act(self, game: WikiRaceGame) -> dict:
        messages = [self.llm.user_message(self.observation(game))]
        log = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "tool_calls": [], "text": []}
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
                messages.append(self.llm.user_message("You must make a move now: call click_link" +
                                                      (" or backtrack." if "backtrack" in self.enabled else ".")))
                nudged = True
                continue

            results = []
            for call in resp.tool_calls:
                entry = {"name": call.name, "args": call.args}
                try:
                    if call.name in ("click_link", "backtrack") and call.name in {s["name"] for s in self.specs}:
                        entry["result"] = self._do_action(game, call.name, call.args)
                        log["tool_calls"].append(entry)
                        return log  # one move per act(); any later calls in this response are dropped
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
