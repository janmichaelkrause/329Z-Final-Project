"""Shared fixtures: a tiny hand-built Wikipedia-like graph and a scripted fake LLM.

The tests need the benchmark package (for WikiGraph and the prompt), but not the
real graph snapshot or any API key.
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "LLM-WikiRace-Benchmark" / "src"))

# The benchmark's package __init__ imports openai. Stub it if it is not installed.
try:
    import openai  # noqa: F401
except ImportError:
    stub = types.ModuleType("openai")
    stub.AsyncOpenAI = stub.OpenAI = object
    sys.modules["openai"] = stub

from LLM_wikirace.data_utils import WikiGraph  # noqa: E402

from wikiagent.llm import LLMClient, LLMResponse, ToolCall  # noqa: E402

TITLES = [
    "Banana",          # 0 start
    "Plantain",        # 1
    "Fruit",           # 2
    "Southeast Asia",  # 3
    "Eurasia",         # 4
    "Italy",           # 5
    "Ferrari",         # 6 target
    "Banana bread",    # 7 dead-endish
    "Baking",          # 8
    "Car",             # 9
    "Racing",          # 10
]
EDGES = [
    (0, 1), (0, 2), (0, 3), (0, 7),
    (1, 0), (1, 2),
    (2, 0), (2, 1), (2, 8),
    (3, 0), (3, 4),
    (4, 3), (4, 5),
    (5, 4), (5, 6), (5, 9),
    (6, 5), (6, 9), (6, 10),
    (7, 8), (7, 0),
    (8, 7), (8, 2),
    (9, 10), (9, 6), (9, 0),
    (10, 9), (10, 6),
]
START, TARGET = 0, 6


@pytest.fixture
def graph():
    n = len(TITLES)
    edges = np.array(sorted(EDGES))
    counts = np.bincount(edges[:, 0], minlength=n)
    row_ptr = np.concatenate([[0], np.cumsum(counts)])
    return WikiGraph(row_ptr, edges[:, 1].astype(np.int32), {str(i): t for i, t in enumerate(TITLES)})


class FakeLLM(LLMClient):
    """Replays a fixed list of LLMResponses, using the OpenAI message format."""

    def __init__(self, script: list[LLMResponse]):
        self.model, self.provider = "fake-model", "openai"
        self.script = list(script)
        self.seen: list[list] = []

    def chat(self, system, messages, tools=None):
        self.seen.append(list(messages))
        if not self.script:
            raise RuntimeError("FakeLLM script exhausted")
        return self.script.pop(0)


def call(name, cid="c1", **args):
    return LLMResponse("", [ToolCall(cid, name, args)], 10, 2)


def text(t):
    return LLMResponse(t, [], 10, 2)


@pytest.fixture
def fake_llm():
    return FakeLLM
