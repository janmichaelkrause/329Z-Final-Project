"""A human player in the terminal: the human baseline and the live demo.

The player sees what the agents see: the target, the current page, the path so far, and the
same candidate links (the benchmark's 50-closest rule applies to humans too). True distances
are never shown. Commands:

    <number>        click that link (one move)
    b               go back to the previous page (one move, like a browser's back button)
    b <title>       jump back to any earlier page on the path (one move)
    r [number]      read the intro of the current page or a linked page (free)
    f <text>        filter: list only links containing <text> (free)
    q               give up
"""

from __future__ import annotations

import shutil
import time

from ..env import InvalidAction, WikiRaceGame
from .base import Agent

HELP = "Commands: <number> click · b back · b <page> jump back · r [n] read · f <text> filter · q give up"


class HumanAgent(Agent):
    name = "human"

    def __init__(self, player: str = "anonymous", allow_read: bool = True, input_fn=input, print_fn=print):
        self.player = player
        self.allow_read = allow_read
        self.input = input_fn
        self.print = print_fn

    def config(self) -> dict:
        return {"agent": self.name, "player": self.player, "allow_read": self.allow_read}

    def reset(self, game: WikiRaceGame) -> None:
        self.print(f"\n{'=' * 60}\nNew game: {game.current_title}  ->  {game.target_title}"
                   f"\nYou have {game.max_steps} moves.\n{HELP}\n{'=' * 60}")

    # ------------------------------------------------------------ display
    def _links(self, game: WikiRaceGame, needle: str | None = None) -> None:
        cands = game.candidates()
        if needle:
            cands = [c for c in cands if needle.casefold() in c.title.casefold()]
        cells = [f"{c.index:>2} {c.title}{' *' if game.visit_counts[c.page_id] else ''}" for c in cands]
        if not cells:
            self.print("  (no matching links)")
            return
        width = min(max(len(x) for x in cells) + 3, 48)
        cols = max(1, shutil.get_terminal_size((100, 24)).columns // width)
        rows = -(-len(cells) // cols)
        for r in range(rows):
            line = "".join(cells[r + k * rows][: width - 1].ljust(width) for k in range(cols) if r + k * rows < len(cells))
            self.print("  " + line.rstrip())

    def _show(self, game: WikiRaceGame) -> None:
        self.print(f"\n--- Move {game.steps + 1}/{game.max_steps} ---   Target: {game.target_title}")
        self.print(f"You are on: {game.current_title}")
        if game.steps:
            self.print("Path: " + " -> ".join(game.path_titles))
        self.print(f"Links ({len(game.candidates())}, * = visited):")
        self._links(game)

    # ------------------------------------------------------------ turn
    def act(self, game: WikiRaceGame) -> dict:
        self._show(game)
        t0 = time.time()
        reads = 0
        while True:
            try:
                cmd = self.input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                cmd = "q"
            try:
                if cmd.isdigit():
                    game.click(int(cmd))
                    return {"choice": int(cmd), "think_time": round(time.time() - t0, 1), "reads": reads}
                if cmd == "b" or cmd.startswith("b "):
                    target = cmd[2:].strip()
                    options = game.backtrack_options()
                    if not options:
                        raise InvalidAction("Nothing to go back to yet.")
                    if not target:
                        target = game.title(game.path_ids[-2]) if len(game.path_ids) > 1 else options[0]
                    match = next((o for o in options if o.casefold() == target.casefold()), target)
                    game.backtrack(match)
                    return {"backtrack": match, "think_time": round(time.time() - t0, 1), "reads": reads}
                if cmd == "r" or cmd.startswith("r "):
                    if not self.allow_read:
                        raise InvalidAction("Reading is turned off for this game.")
                    from ..tools import read_page

                    arg = cmd[2:].strip()
                    title = game.current_title if not arg else game.candidates()[int(arg)].title
                    self.print(f"\n{title}:\n{read_page(title, max_chars=800)}\n")
                    reads += 1
                    continue
                if cmd.startswith("f "):
                    self._links(game, cmd[2:].strip())
                    continue
                if cmd == "q":
                    game.fail("gave_up")
                    return {"gave_up": True, "think_time": round(time.time() - t0, 1), "reads": reads}
                if cmd in ("", "?", "h", "help"):
                    self.print(HELP)
                    continue
                self.print(f"Didn't understand '{cmd}'. {HELP}")
            except (InvalidAction, IndexError, ValueError) as e:
                self.print(f"  {e}")
            except Exception as e:  # e.g. Wikipedia unreachable; reading is optional
                self.print(f"  Could not read the page: {type(e).__name__}")
