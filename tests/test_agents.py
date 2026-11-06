from conftest import START, TARGET, call, text

from wikiagent.agents import BareLLMAgent, GreedyEmbeddingAgent, ToolAgent
from wikiagent.agents.baselines import parse_choice
from wikiagent.embeddings import HashEmbedder
from wikiagent.env import WikiRaceGame


def idx(game, title):
    return next(c.index for c in game.candidates() if c.title == title)


def test_parse_choice_matches_benchmark_rule():
    titles = ["A", "B", "C"]
    assert parse_choice("I'll go with 2", titles) == 2
    assert parse_choice("Option 7 is invalid, so 1", titles) == 1
    assert parse_choice("Let's click B", titles) == 1
    assert parse_choice("no idea", titles) == 0


def test_greedy_takes_target_when_visible_and_avoids_loops(graph):
    g = WikiRaceGame(graph, 9, TARGET)  # Car links to Ferrari directly
    GreedyEmbeddingAgent(HashEmbedder()).act(g)
    assert g.status == "completed"

    g = WikiRaceGame(graph, START, TARGET, max_steps=30)
    agent = GreedyEmbeddingAgent(HashEmbedder())
    while not g.done:
        agent.act(g)
    assert max(g.visit_counts.values()) <= 3  # loop avoidance keeps it moving


def test_bare_agent_uses_benchmark_prompt(graph, fake_llm):
    g = WikiRaceGame(graph, START, TARGET)
    llm = fake_llm([text(f"The answer is {idx(g, 'Southeast Asia')}")])
    info = BareLLMAgent(llm).act(g)
    assert g.current_title == "Southeast Asia" and info["llm_calls"] == 1
    prompt = llm.seen[0][0]["content"]
    assert "Ferrari" in prompt and "Which link should you click" in prompt


def test_tool_agent_info_tools_then_click(graph, fake_llm):
    g = WikiRaceGame(graph, START, TARGET)
    sea = idx(g, "Southeast Asia")
    llm = fake_llm([
        call("rank_links", "a", top_k=2),
        call("lookahead", "b", index=sea),
        call("click_link", "c", index=99),   # invalid: error goes back to the model, no move used
        call("click_link", "d", index=sea),
    ])
    log = ToolAgent(llm, HashEmbedder(), tools=("memory", "rank", "lookahead")).act(g)
    assert g.current_title == "Southeast Asia" and g.steps == 1
    names = [c["name"] for c in log["tool_calls"]]
    assert names == ["rank_links", "lookahead", "click_link", "click_link"]
    assert "Eurasia" in log["tool_calls"][1]["result"]
    assert log["tool_calls"][2].get("error")
    assert log["llm_calls"] == 4 and log["input_tokens"] == 40


def test_tool_agent_backtrack_and_memory(graph, fake_llm):
    g = WikiRaceGame(graph, START, TARGET)
    g.click_title("Banana bread")
    agent = ToolAgent(fake_llm([call("backtrack", page="Banana")]), None, tools=("memory", "backtrack"))
    obs = agent.observation(g)
    assert "Pages you can backtrack to: Banana" in obs and "[visited]" in obs
    agent.act(g)
    assert g.current_title == "Banana" and g.moves[-1].kind == "backtrack"
    # A deliberate backtrack lists the page left as a dead end but does not trigger the loop warning.
    assert "WARNING" not in agent.observation(g) and "dead ends" in agent.observation(g)


def test_tool_agent_without_memory_hides_markers(graph, fake_llm):
    g = WikiRaceGame(graph, START, TARGET)
    g.click_title("Plantain")
    obs = ToolAgent(fake_llm([]), None, tools=()).observation(g)
    assert "[visited]" not in obs and "backtrack" not in obs


def test_tool_agent_falls_back_to_text_parsing(graph, fake_llm):
    g = WikiRaceGame(graph, START, TARGET)
    sea = idx(g, "Southeast Asia")
    llm = fake_llm([text("thinking..."), text(f"I pick {sea}")])
    log = ToolAgent(llm, None, tools=("memory",)).act(g)
    assert g.current_title == "Southeast Asia" and log["tool_calls"][-1]["fallback"]
