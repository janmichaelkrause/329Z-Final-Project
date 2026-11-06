from .base import Agent
from .baselines import BareLLMAgent, GreedyEmbeddingAgent, RandomAgent
from .tool_agent import ALL_TOOLS, ToolAgent

AGENTS = ("random", "greedy", "bare", "tool")


def build_agent(
    kind: str,
    model: str | None = None,
    provider: str | None = None,
    tools: str = "all",
    embedder: str = "sbert",
    temperature: float | None = None,
    max_tokens: int = 4096,
    reasoning_effort: str | None = None,
    seed: int = 0,
    llm=None,
) -> Agent:
    """Construct an agent from CLI-style options. `llm` can be injected (used by tests)."""
    from ..embeddings import get_embedder
    from ..llm import LLMClient

    if kind == "random":
        return RandomAgent(seed)
    if kind == "greedy":
        return GreedyEmbeddingAgent(get_embedder(embedder))

    if llm is None:
        assert model, f"--model is required for the '{kind}' agent"
        llm = LLMClient(model, provider=provider, temperature=temperature, max_tokens=max_tokens,
                        reasoning_effort=reasoning_effort)
    if kind == "bare":
        return BareLLMAgent(llm)
    if kind == "tool":
        enabled = ALL_TOOLS if tools == "all" else tuple(t for t in tools.split(",") if t and t != "none")
        emb = get_embedder(embedder) if "rank" in enabled else None
        return ToolAgent(llm, emb, enabled)
    raise ValueError(f"Unknown agent '{kind}'. Choose from {AGENTS}.")
