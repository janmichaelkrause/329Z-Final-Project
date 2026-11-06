from .base import Agent
from .baselines import BareLLMAgent, GreedyEmbeddingAgent, RandomAgent
from .human import HumanAgent
from .tool_agent import ALL_TOOLS, KNOWN_TOOLS, ToolAgent

AGENTS = ("random", "greedy", "bare", "tool", "human")


def parse_tools(spec: str) -> tuple[str, ...]:
    """'all' (the five proposal components), 'none', or a comma list; 'all' can be extended, e.g. 'all,plan'."""
    out: list[str] = []
    for t in (x.strip() for x in spec.split(",")):
        if t == "all":
            out.extend(ALL_TOOLS)
        elif t and t != "none":
            out.append(t)
    unknown = set(out) - set(KNOWN_TOOLS)
    if unknown:
        raise ValueError(f"Unknown tools {sorted(unknown)}. Choose from {KNOWN_TOOLS}, 'all' or 'none'.")
    return tuple(dict.fromkeys(out))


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
    player: str | None = None,
) -> Agent:
    """Construct an agent from CLI-style options. `llm` can be injected (used by tests)."""
    from ..embeddings import get_embedder
    from ..llm import LLMClient

    if kind == "random":
        return RandomAgent(seed)
    if kind == "greedy":
        return GreedyEmbeddingAgent(get_embedder(embedder))
    if kind == "human":
        return HumanAgent(player=player or "anonymous", allow_read="read" in parse_tools(tools))

    if llm is None:
        assert model, f"--model is required for the '{kind}' agent"
        llm = LLMClient(model, provider=provider, temperature=temperature, max_tokens=max_tokens,
                        reasoning_effort=reasoning_effort)
    if kind == "bare":
        return BareLLMAgent(llm)
    if kind == "tool":
        enabled = parse_tools(tools)
        emb = get_embedder(embedder) if "rank" in enabled else None
        return ToolAgent(llm, emb, enabled)
    raise ValueError(f"Unknown agent '{kind}'. Choose from {AGENTS}.")
