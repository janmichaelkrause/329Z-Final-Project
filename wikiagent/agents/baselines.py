"""Baselines: random walk, embedding-greedy with loop avoidance, and bare benchmark prompting."""

from __future__ import annotations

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


class GreedyEmbeddingAgent(Agent):
    """Follow the link whose title is most similar to the target (Ebrahimi et al., 2025).

    Loop avoidance: prefer links not yet visited; if every link was visited, take the
    least-visited one, breaking ties by similarity. No LLM calls.
    """

    name = "greedy"

    def __init__(self, embedder: Embedder, loop_avoidance: bool = True):
        self.embedder = embedder
        self.loop_avoidance = loop_avoidance

    def act(self, game: WikiRaceGame) -> dict:
        cands = game.candidates()
        for c in cands:
            if c.page_id == game.target_id:
                game.click(c.index)
                return {"choice": c.index, "reason": "target in links"}
        sims = self.embedder.similarity(game.target_title, [c.title for c in cands])
        if self.loop_avoidance:
            key = lambda i: (game.visit_counts[cands[i].page_id], -sims[i])
        else:
            key = lambda i: -sims[i]
        best = min(range(len(cands)), key=key)
        game.click(best)
        return {"choice": best, "similarity": round(float(sims[best]), 4)}

    def config(self) -> dict:
        return {"agent": self.name, "embedder": self.embedder.name, "loop_avoidance": self.loop_avoidance}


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
            "llm_calls": 1,
        }

    def config(self) -> dict:
        return {"agent": self.name, "model": self.llm.model, "provider": self.llm.provider}


def parse_choice(answer: str, titles: list[str]) -> int:
    """Same rule as the benchmark: last valid number, else last mentioned title, else 0."""
    for num in reversed(re.findall(r"\b\d+\b", answer)):
        if 0 <= int(num) < len(titles):
            return int(num)
    mentioned = sorted((t for t in titles if t in answer), key=answer.index)
    return titles.index(mentioned[-1]) if mentioned else 0
