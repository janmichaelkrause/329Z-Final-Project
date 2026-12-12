from .base import Agent
from .baselines import BareLLMAgent, GreedyEmbeddingAgent, LandmarkSearchAgent, RandomAgent
from .guide import GuideAgent
from .human import HumanAgent
from .tool_agent import ALL_TOOLS, KNOWN_TOOLS, ToolAgent

AGENTS = ("random", "greedy", "landmark", "guide", "bare", "tool", "human")


def parse_tools(spec: str) -> tuple[str, ...]:
    """'all' (the five proposal components), 'none', or a comma list.

    'all' can be extended ('all,hubs') or reduced for ablations ('all,-lookahead').
    """
    out: list[str] = []
    removed: set[str] = set()
    for t in (x.strip() for x in spec.split(",")):
        if t == "all":
            out.extend(ALL_TOOLS)
        elif t.startswith("-"):
            removed.add(t[1:])
        elif t and t != "none":
            out.append(t)
    unknown = (set(out) | removed) - set(KNOWN_TOOLS)
    if unknown:
        raise ValueError(f"Unknown tools {sorted(unknown)}. Choose from {KNOWN_TOOLS}, 'all' or 'none'.")
    return tuple(t for t in dict.fromkeys(out) if t not in removed)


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
    policy: str | None = None,
    queries: int | None = None,
    recall: bool = False,
    search: str | None = None,
    previews: int = 0,
    autopilot: bool = False,
    bridges: int = 0,
    aim: bool = False,
    no_revisit: bool = False,
) -> Agent:
    """Construct an agent from CLI-style options. `llm` can be injected (used by tests).

    `queries`: backward-search lookups per move, for the landmark agent and the tool agent's autoexpand/recall
    (default 6; 0 means only the target's own backlinks).
    `search`: order of that backward search, bfs (default) or dive (see LandmarkSearchAgent).
    `previews`: forward previews per move for the same two agents (0: none). `autopilot`: the tool agent follows
    known routes without an LLM call.
    `bridges`: guide agent only; how many pages the LLM may propose as bridges to the target (0: none).
    `no_revisit`: guide agent only; when the LLM names only visited pages, take the script's rule instead (the
    least-visited link, then the biggest), so the agent leaves closed pockets of pages instead of circling in them.
    `recall`: landmark and guide agents; backlinks come from the LLM's memory (needs `model`), not from the graph.
    `policy`: greedy agent sim (default), hub or hybrid:TAU; landmark agent's forward rule hub (default), sim or lmsim.
    """
    from ..embeddings import get_embedder
    from ..llm import LLMClient

    if kind == "random":
        return RandomAgent(seed)
    if kind == "greedy":
        name, _, tau = (policy or "sim").partition(":")  # e.g. "hybrid:0.5"
        return GreedyEmbeddingAgent(get_embedder(embedder), policy=name, **({"tau": float(tau)} if tau else {}))
    if kind == "landmark":
        forward = policy or "hub"
        memory = None
        if recall:
            from ..recall import BacklinkRecall

            assert llm or model, "--recall needs --model"
            memory = BacklinkRecall(llm or LLMClient(model, provider=provider, temperature=temperature,
                                                     max_tokens=max_tokens, reasoning_effort=reasoning_effort))
        return LandmarkSearchAgent(queries_per_move=6 if queries is None else queries, forward=forward,
                                   embedder=get_embedder(embedder) if forward != "hub" else None, recall=memory,
                                   search=search or "bfs", previews_per_move=previews)
    if kind == "human":
        return HumanAgent(player=player or "anonymous", allow_read="read" in parse_tools(tools))

    if llm is None:
        assert model, f"--model is required for the '{kind}' agent"
        llm = LLMClient(model, provider=provider, temperature=temperature, max_tokens=max_tokens,
                        reasoning_effort=reasoning_effort)
    if kind == "bare":
        return BareLLMAgent(llm)
    if kind == "guide":
        return GuideAgent(llm, queries_per_move=6 if queries is None else queries, search=search or "dive",
                          previews_per_move=previews, bridges=bridges, aim=aim,
                          recall=recall, no_revisit=no_revisit)
    if kind == "tool":
        enabled = parse_tools(tools)
        emb = get_embedder(embedder) if "rank" in enabled else None
        return ToolAgent(llm, emb, enabled, **({} if queries is None else {"auto_expansions": queries}),
                         **({} if search is None else {"search": search}), previews=previews, autopilot=autopilot)
    raise ValueError(f"Unknown agent '{kind}'. Choose from {AGENTS}.")
