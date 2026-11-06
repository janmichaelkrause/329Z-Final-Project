from __future__ import annotations

from ..env import WikiRaceGame


class Agent:
    """An agent makes exactly one move (click or backtrack) per `act` call.

    `act` returns a JSON-serializable dict describing what happened in that move
    (LLM text, tool calls, token usage), which the runner writes to the trajectory log.
    """

    name = "agent"

    def reset(self, game: WikiRaceGame) -> None:
        pass

    def act(self, game: WikiRaceGame) -> dict:
        raise NotImplementedError

    def config(self) -> dict:
        return {"agent": self.name}
