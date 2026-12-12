"""Opt-in components (hubs, backlinks, vplan, notes), the no-leak choice rule, and ablation syntax."""

import pytest
from conftest import START, TARGET, call

from wikiagent.agents import ToolAgent, parse_tools
from wikiagent.agents.tool_agent import PLAN_STALE
from wikiagent.env import WikiRaceGame


def idx(game, title):
    return next(c.index for c in game.candidates() if c.title == title)


def test_parse_tools_ablation_and_extension():
    assert parse_tools("all,-lookahead") == ("memory", "backtrack", "rank", "read")
    assert parse_tools("all,hubs,notes")[-2:] == ("hubs", "notes")
    with pytest.raises(ValueError):
        parse_tools("all,-teleport")


def test_graph_helpers(graph):
    g = WikiRaceGame(graph, START, TARGET)
    assert g.out_degree(START) == 4
    assert sorted(g.title(p) for p in g.backlinks()) == ["Car", "Italy", "Racing"]
    assert g.links_to(5, 6) and not g.links_to(4, 6)
    assert g.find_page("southeast_asia") == 3 and g.find_page("Narnia") is None


def test_random_choice_rule_is_fixed_per_page_and_keeps_target(graph):
    g = WikiRaceGame(graph, START, TARGET, max_choices=2, choice_rule="random")
    first = [c.title for c in g.candidates()]
    assert len(first) == 2 and [c.title for c in g.candidates()] == first
    # Italy links to Eurasia, Ferrari and Car; with room for one link, the target is the one kept.
    assert [c.title for c in WikiRaceGame(graph, 5, TARGET, max_choices=1, choice_rule="random").candidates()] == ["Ferrari"]
    # Without the leak, the shown link is not always the closest one.
    shown = {WikiRaceGame(graph, START, TARGET, max_choices=1, choice_rule="random", seed=s).candidates()[0].title
             for s in range(20)}
    closest = {WikiRaceGame(graph, START, TARGET, max_choices=1, seed=s).candidates()[0].title for s in range(20)}
    assert closest == {"Southeast Asia"} and len(shown) > 1
    with pytest.raises(AssertionError):
        WikiRaceGame(graph, START, TARGET, choice_rule="oracle")


def test_hubs_show_link_counts(graph, fake_llm):
    agent = ToolAgent(fake_llm([]), None, tools=("memory", "hubs"))
    g = WikiRaceGame(graph, START, TARGET)
    agent.reset(g)
    assert "Southeast Asia (2 links)" in agent.observation(g) and "zoom" not in agent.system
    assert "pages with many links" in agent.system


def test_backlinks_tool_and_tags(graph, fake_llm):
    agent = ToolAgent(fake_llm([]), None, tools=("backlinks",))
    g = WikiRaceGame(graph, 4, TARGET)  # Eurasia links to Italy, which links to Ferrari
    agent.reset(g)
    obs = agent.observation(g)
    assert "Italy [links to target]" in obs and "3 pages link to the target" in obs
    out = agent._run_info_tool(g, "what_links_here", {})
    assert out.startswith("3 pages link to Ferrari") and "Italy (3 links) [on this page]" in out
    out = agent._run_info_tool(g, "what_links_here", {"page": "italy"})  # any page, to chain backwards
    assert out.startswith("2 pages link to Italy") and "Eurasia" in out and "Ferrari" in out
    with pytest.raises(ValueError):
        agent._run_info_tool(g, "what_links_here", {"page": "Narnia"})


def test_vplan_checks_hops_and_only_suggests_replans(graph, fake_llm):
    g = WikiRaceGame(graph, START, TARGET)
    sea = idx(g, "Southeast Asia")
    agent = ToolAgent(fake_llm([
        call("click_link", "a", index=sea),  # blocked: vplan still needs a first plan
        call("set_plan", "b", route=["Southeast Asia", "Eurasia", "Narnia", "Ferrari"]),
        call("click_link", "c", index=sea),
    ]), None, tools=("memory", "vplan"))
    agent.reset(g)
    log = agent.act(g)
    assert g.current_title == "Southeast Asia" and log["tool_calls"][0].get("error")
    report = log["tool_calls"][1]["result"]
    assert "Narnia" in report and "2 of 3 are direct links" in report
    st = agent.plan_state(g)
    assert st.route == ["Southeast Asia", "Eurasia", "Ferrari"] and st.unverified == ["Eurasia -> Ferrari"]
    assert "Hops without a direct link: Eurasia -> Ferrari" in agent.observation(g)

    while g.steps <= PLAN_STALE:  # wander off the plan
        g.click_title("Banana" if g.current_title == "Southeast Asia" else "Southeast Asia")
    st.next_idx = 0
    st.progress_step = 0
    assert "Consider a new route" in agent.observation(g) and not agent.needs_plan(g)
    agent.llm = fake_llm([call("click_link", index=0)])
    agent.act(g)  # a stale verified plan does not block the move
    assert g.steps == PLAN_STALE + 2


def test_vplan_rejects_route_of_unknown_pages(graph, fake_llm):
    agent = ToolAgent(fake_llm([]), None, tools=("vplan",))
    g = WikiRaceGame(graph, START, TARGET)
    agent.reset(g)
    with pytest.raises(ValueError):
        agent._run_info_tool(g, "set_plan", {"route": ["Narnia", "Atlantis"]})


def test_plan_and_vplan_are_exclusive(fake_llm):
    with pytest.raises(AssertionError):
        ToolAgent(fake_llm([]), None, tools=("plan", "vplan"))


def test_notes_persist_and_reflection_after_backtrack(graph, fake_llm):
    g = WikiRaceGame(graph, START, TARGET)
    agent = ToolAgent(fake_llm([
        call("write_notes", "a", text="Go via Asia to Europe, then Italy."),
        call("click_link", "b", index=idx(g, "Banana bread")),
    ]), None, tools=("backtrack", "notes"))
    agent.reset(g)
    assert "Your notes: (none yet)" in agent.observation(g)
    log = agent.act(g)
    assert log["notes"] == "Go via Asia to Europe, then Italy."
    obs = agent.observation(g)
    assert "Your notes: Go via Asia" in obs and "write_notes: what went wrong" not in obs
    g.backtrack("Banana")
    assert "You just backtracked" in agent.observation(g)
    agent.reset(g)
    assert agent._notes[id(g)] == ""


def test_greedy_hub_and_hybrid_policies(graph):
    from wikiagent.agents import GreedyEmbeddingAgent
    from wikiagent.embeddings import HashEmbedder

    g = WikiRaceGame(graph, START, TARGET)
    info = GreedyEmbeddingAgent(HashEmbedder(), policy="hub").act(g)
    assert info["mode"] == "hub" and g.current_title == "Fruit"  # Fruit has the most links (3); ties go to order
    g = WikiRaceGame(graph, START, TARGET)
    assert GreedyEmbeddingAgent(HashEmbedder(), policy="hybrid", tau=2.0).act(g)["mode"] == "hub"
    g = WikiRaceGame(graph, START, TARGET)
    assert GreedyEmbeddingAgent(HashEmbedder(), policy="hybrid", tau=-1.0).act(g)["mode"] == "sim"
    assert "policy" not in GreedyEmbeddingAgent(HashEmbedder()).config()


def test_existing_prompts_unchanged(fake_llm):
    # New components must not change the prompt of configurations that were already run.
    a = ToolAgent(fake_llm([]), None, tools=("memory", "backtrack", "read", "lookahead"))
    assert "Every turn must end with exactly one move: call click_link or backtrack." in a.system
    assert "Each click_link or backtrack costs one move." in a.system and "go_to" not in a.system
    b = ToolAgent(fake_llm([]), None, tools=("read",))
    assert b.system.endswith("call click_link.")


def test_follow_reaches_links_that_are_not_shown(graph):
    g = WikiRaceGame(graph, START, TARGET, max_choices=1, choice_rule="random")
    shown = g.candidates()[0].title
    hidden = next(c.title for c in g.all_links() if c.title != shown)
    assert len(g.all_links()) == 4
    g.follow(hidden.lower())
    assert g.current_title == hidden and g.moves[-1].kind == "click"
    with pytest.raises(Exception):
        g.follow("Narnia")


def test_find_tool_and_go_to_action(graph, fake_llm):
    g = WikiRaceGame(graph, START, TARGET, max_choices=1, choice_rule="random")
    agent = ToolAgent(fake_llm([call("find_on_page", "a", text="bread"), call("go_to", "b", title="Banana bread")]),
                      None, tools=("memory", "find"))
    agent.reset(g)
    assert "go_to" in agent.system and "click_link or go_to" in agent.system
    log = agent.act(g)
    assert "Banana bread" in log["tool_calls"][0]["result"] and g.current_title == "Banana bread"


def test_landmarks_backward_search(graph, fake_llm):
    g = WikiRaceGame(graph, 3, TARGET)  # Southeast Asia -> Eurasia -> Italy -> Ferrari
    agent = ToolAgent(fake_llm([]), None, tools=("memory", "landmarks"))
    agent.reset(g)
    assert "find" in agent.enabled
    obs = agent.observation(g)
    assert "Landmarks (3 known): Italy (1 from target)" in obs or "Landmarks (3 known):" in obs
    assert "Landmarks linked from this page" not in obs  # nothing near yet
    out = agent._run_info_tool(g, "what_links_here", {"page": "Italy"})
    assert "Eurasia (2 links) [landmark: 2 from target] [linked from this page]" in out
    obs = agent.observation(g)
    assert "Landmarks linked from this page: Eurasia (2 from target)" in obs
    assert "Eurasia [landmark: 2 from target]" in obs
    g.click_title("Eurasia")
    assert "Known route to the target (2 clicks): Eurasia -> Italy -> Ferrari" in agent.observation(g)
    # Asking about a page that is not a landmark shows its backlinks but adds nothing.
    n = len(agent.landmarks(g))
    out = agent._run_info_tool(g, "what_links_here", {"page": "Baking"})
    assert "not a landmark" in out and len(agent.landmarks(g)) == n


def test_landmarks_and_backlinks_are_exclusive(fake_llm):
    with pytest.raises(AssertionError):
        ToolAgent(fake_llm([]), None, tools=("backlinks", "landmarks"))


def test_all_links_rule_shows_everything(graph):
    g = WikiRaceGame(graph, START, TARGET, max_choices=2, choice_rule="all")
    titles = [c.title for c in g.candidates()]
    assert sorted(titles) == sorted(c.title for c in g.all_links()) and len(titles) == 4
    assert [c.title for c in g.candidates()] == titles  # same order on every visit
    small = WikiRaceGame(graph, 3, TARGET, choice_rule="all")  # 2 links: same as the other rules
    assert [c.title for c in small.candidates()] == [c.title for c in WikiRaceGame(graph, 3, TARGET).candidates()]


def test_landmark_search_control_solves_small_graph(graph):
    from wikiagent.agents import LandmarkSearchAgent

    g = WikiRaceGame(graph, START, TARGET, max_choices=1, choice_rule="random")
    agent = LandmarkSearchAgent()
    agent.reset(g)
    while not g.done:
        info = agent.act(g)
    assert g.status == "completed" and info["mode"] == "landmark"
    assert g.steps == g.shortest_path_len  # on this tiny graph backward search finds the shortest route


class SpecLLM:
    """FakeLLM that also records which tools were offered on each call."""

    def __init__(self, fake_llm, script):
        self.inner = fake_llm(script)
        self.offered: list[list[str]] = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def chat(self, system, messages, tools=None):
        self.offered.append([t["name"] for t in tools or []])
        return self.inner.chat(system, messages, tools)


def test_frontier_lists_unexpanded_landmarks_and_answers_repeats_for_free(graph, fake_llm):
    g = WikiRaceGame(graph, 3, TARGET)  # Southeast Asia -> Eurasia -> Italy -> Ferrari
    llm = SpecLLM(fake_llm, [call("what_links_here", "a", page="Ferrari"), call("what_links_here", "b", page="Italy"),
                             call("what_links_here", "c", page="Italy"), call("go_to", "d", title="Eurasia")])
    agent = ToolAgent(llm, None, tools=("memory", "frontier"), max_tool_calls_per_move=1)
    agent.reset(g)
    assert {"landmarks", "find"} <= agent.enabled and "expand several" in agent.system
    spec = next(s for s in agent.specs if s["name"] == "what_links_here")
    assert "top_k" not in spec["parameters"]["properties"]
    obs = agent.observation(g)
    assert "Landmarks (3 known; 1 expanded, the target included). Not yet expanded, closest to the target first: " in obs
    log = agent.act(g)
    calls = log["tool_calls"]
    assert "already expanded (from the start)" in calls[0]["result"] and calls[0]["repeat"]
    assert "Eurasia (2 links) [landmark: 2 from target] [linked from this page]" in calls[1]["result"]
    assert "already expanded (at move 1)" in calls[2]["result"] and calls[2]["repeat"]
    # The repeat on the target used no tool call, so the real expansion still got the full tool list;
    # after it the budget (1) was spent, and the repeat after that did not use more.
    assert "what_links_here" in llm.offered[1] and "what_links_here" not in llm.offered[2]
    assert g.current_title == "Eurasia" and log["landmarks"] == 4 and log["expanded"] == 2
    frontier_line = next(line for line in agent.observation(g).splitlines() if line.startswith("Landmarks ("))
    assert "Italy" not in frontier_line and "Car (1 from target)" in frontier_line  # Italy is expanded now


def test_autoexpand_runs_the_scripts_backward_search(graph, fake_llm):
    from wikiagent.agents import LandmarkSearchAgent

    g = WikiRaceGame(graph, START, TARGET)
    agent = ToolAgent(fake_llm([call("go_to", "a", title="Southeast Asia")]), None, tools=("memory", "autoexpand"))
    agent.reset(g)
    assert "what_links_here" not in [s["name"] for s in agent.specs]
    assert "found for you automatically" in agent.system and "Call what_links_here" not in agent.system
    log = agent.act(g)
    assert log["auto_expanded"] == 4 and g.current_title == "Southeast Asia"
    assert "Landmarks linked from this page: Southeast Asia (3 from target" in agent.llm.seen[0][0]["content"]
    assert "found automatically), biggest first: " in agent.llm.seen[0][0]["content"]
    # Same landmarks as the no-LLM script after its first move from the same page.
    g2 = WikiRaceGame(graph, START, TARGET)
    script = LandmarkSearchAgent()
    script.reset(g2)
    script.act(g2)
    assert set(agent.landmarks(g)) == set(script._state[id(g2)][0])
    with pytest.raises(ValueError):
        agent._run_info_tool(g, "what_links_here", {"page": "Italy"})


def test_landmark_variants_are_exclusive(fake_llm):
    with pytest.raises(AssertionError):
        ToolAgent(fake_llm([]), None, tools=("frontier", "autoexpand"))
    with pytest.raises(AssertionError):
        ToolAgent(fake_llm([]), None, tools=("backlinks", "frontier"))


def test_landmark_control_forward_rules(graph):
    from wikiagent.agents import LandmarkSearchAgent, build_agent
    from wikiagent.embeddings import get_embedder

    assert "forward" not in build_agent("landmark").config()
    assert build_agent("landmark", policy="lmsim", embedder="hash").config()["forward"] == "lmsim"
    for forward in ("sim", "lmsim"):
        g = WikiRaceGame(graph, START, TARGET, max_choices=1, choice_rule="random")
        agent = LandmarkSearchAgent(forward=forward, embedder=get_embedder("hash"))
        agent.reset(g)
        while not g.done:
            agent.act(g)
        assert g.status == "completed"
    with pytest.raises(AssertionError):
        LandmarkSearchAgent(forward="sim")


def test_recall_searches_backwards_from_memory_and_drops_false_routes(graph, fake_llm):
    from conftest import text

    g = WikiRaceGame(graph, START, TARGET)
    llm = fake_llm([
        text("Italy\n- Baking\n3. Not A Page"),   # what links to Ferrari? Italy does, Baking does not
        text("Eurasia"),                          # ... to Italy
        text("Fruit\nBanana bread"),              # ... to Baking: now Banana links to a landmark
        call("go_to", "a", title="Fruit"),
        call("go_to", "b", title="Baking"),
        text("Southeast Asia"), text("Banana"), text("Fruit"),  # after the false route: to Eurasia, SE Asia, Banana
        call("go_to", "c", title="Fruit"),
    ])
    agent = ToolAgent(llm, None, tools=("memory", "recall"), recall_lookahead=False)  # check routes on arrival only
    agent.reset(g)
    assert "what_links_here" not in [s["name"] for s in agent.specs] and "recalled from memory" in agent.system
    assert {"autoexpand", "landmarks", "find", "recall"} <= set(agent.config()["tools"])
    log = agent.act(g)
    assert log["recall"][0] == {"page": "Ferrari", "cached": False, "named": 3, "exist": 2, "true": 1, "backlinks": 3}
    assert log["recall_calls"] == 3 and log["llm_calls"] == 4 and log["input_tokens"] == 40 and not log["refuted"]
    assert "recalled from memory, unchecked" in llm.seen[3][0]["content"]
    log = agent.act(g)   # on Fruit: its next step, Baking, is a real link
    assert g.current_title == "Baking" and log["recall_calls"] == 0 and not log["refuted"]
    assert "Recalled route to the target (the next step is a real link" in llm.seen[4][0]["content"]
    log = agent.act(g)   # on Baking: it does not link to Ferrari, so Baking and the pages routed through it go
    lm = agent.landmarks(g)
    assert log["refuted"] and g.find_page("Baking") not in lm and g.find_page("Banana bread") not in lm
    assert lm[g.find_page("Fruit")][0] == 5  # found again, by the true route through Banana
    with pytest.raises(AssertionError):
        ToolAgent(fake_llm([]), None, tools=("frontier", "recall"))


def test_recall_checks_linked_landmarks_one_step_ahead(graph, fake_llm):
    from conftest import text

    g = WikiRaceGame(graph, START, TARGET)
    llm = fake_llm([
        text("Italy\nBaking"), text("Eurasia"), text("Fruit\nBanana bread"),  # as above: Baking is a false landmark
        call("go_to", "a", title="Fruit"),
        text("Southeast Asia"), text("Banana"),   # Baking was dropped from Fruit without going there; search goes on
        call("go_to", "b", title="Banana"),
    ])
    agent = ToolAgent(llm, None, tools=("memory", "recall"))
    agent.reset(g)
    assert agent.config()["recall_lookahead"] is True
    assert agent.act(g)["dropped_ahead"] == 0 and g.current_title == "Fruit"
    log = agent.act(g)   # Fruit links to Baking, whose next step (Ferrari) is not a real link: dropped for free
    lm = agent.landmarks(g)
    assert log["dropped_ahead"] == 1 and not log["refuted"] and log["recall_calls"] == 2
    assert g.find_page("Baking") not in lm and g.current_title == "Banana" and lm[g.find_page("Banana")][0] == 4


def test_landmark_script_with_recalled_backlinks(graph, fake_llm):
    from conftest import text
    from wikiagent.agents import build_agent

    llm = fake_llm([text("Italy\nBaking"), text("Eurasia"), text("Fruit\nBanana bread"),
                    text("Southeast Asia"), text("Banana")])
    agent = build_agent("landmark", llm=llm, recall=True)
    assert agent.config()["backlinks"] == "recall"
    g = WikiRaceGame(graph, START, TARGET)
    agent.reset(g)
    log = agent.act(g)   # Banana bread and Fruit are landmarks through Baking; both really link to it
    assert log["mode"] == "landmark" and log["llm_calls"] == 3 and log["recall"][0]["true"] == 1
    first = g.current_title
    log = agent.act(g)   # Baking does not link to Ferrari: dropped with its landmarks, and the search goes on
    assert g.find_page("Baking") not in agent._state[id(g)][0] and first in ("Fruit", "Banana bread")
    while not g.done and llm.script:
        agent.act(g)
    assert g.find_page("Baking") in agent._refuted[id(g)]


def test_dive_search_is_the_same_in_the_script_and_the_tool_agent(graph, fake_llm):
    from wikiagent.agents import LandmarkSearchAgent, build_agent

    assert build_agent("landmark", search="dive").config()["search"] == "dive"
    assert "search" not in build_agent("landmark").config()
    for queries in (1, 2, 6):
        g, g2 = WikiRaceGame(graph, START, TARGET), WikiRaceGame(graph, START, TARGET)
        agent = ToolAgent(fake_llm([]), None, tools=("memory", "autoexpand"), auto_expansions=queries, search="dive")
        script = LandmarkSearchAgent(queries_per_move=queries, search="dive")
        agent.reset(g), script.reset(g2)
        agent._auto_expand(g)
        script.act(g2)
        lm = agent.landmarks(g)
        assert {p: d for p, (d, _) in lm.items()} == script._state[id(g2)][0]
        assert agent.config()["search"] == "dive" and set(agent.expanded(g)) == script._state[id(g2)][1] | {TARGET}


def test_previews_and_autopilot(graph, fake_llm):
    from wikiagent.agents import LandmarkSearchAgent

    # Same search in the script and the tool agent: no backward lookups, one preview per move.
    g, g2 = WikiRaceGame(graph, START, TARGET), WikiRaceGame(graph, START, TARGET)
    script = LandmarkSearchAgent(queries_per_move=0, search="dive", previews_per_move=1)
    script.reset(g2)
    agent = ToolAgent(fake_llm([call("click_link", "a", index=0)]), None, tools=("memory", "autoexpand"),
                      auto_expansions=0, search="dive", previews=1, autopilot=True)
    agent.reset(g)
    assert agent.config()["previews"] == 1 and agent.config()["autopilot"] is True
    assert "followed for you" in agent.system
    while not g2.done:
        script.act(g2)
    assert g2.status == "completed"
    log = agent.act(g)   # nothing in reach from Banana: the LLM moves
    assert log["llm_calls"] == 1 and log["previews"] == 1 and g.steps == 1
    assert set(agent._seen[id(g)]) <= {c.page_id for c in g.all_links(START)}
    # autopilot never calls the LLM while a route is known
    g3 = WikiRaceGame(graph, 4, TARGET)   # Eurasia links to Italy, which links to Ferrari
    agent = ToolAgent(fake_llm([]), None, tools=("memory", "autoexpand"), autopilot=True)
    agent.reset(g3)
    logs = []
    while not g3.done:
        logs.append(agent.act(g3))
    assert g3.status == "completed" and g3.path_titles == ["Eurasia", "Italy", "Ferrari"]
    assert all(lg["llm_calls"] == 0 and lg["tool_calls"][0]["autopilot"] == "route" for lg in logs)
    with pytest.raises(AssertionError):
        ToolAgent(fake_llm([]), None, tools=("memory",), autopilot=True)


def test_guide_agent_asks_the_llm_only_without_a_route(graph, fake_llm):
    from conftest import text
    from wikiagent.agents import build_agent

    g = WikiRaceGame(graph, START, TARGET)
    links = {c.title: c.index for c in g.candidates()}
    # No lookups: only Ferrari's backlinks (Italy, Car, Racing) are landmarks, none linked from Banana.
    llm = fake_llm([text(f"{links['Plantain']}, {links['Southeast Asia']}"), text("0")])
    agent = build_agent("guide", llm=llm, queries=0, previews=2)
    cfg = agent.config()
    assert cfg["agent"] == "guide" and cfg["search"] == "dive" and cfg["previews_per_move"] == 2
    agent.reset(g)
    log = agent.act(g)   # previews Plantain and Southeast Asia: neither links to a landmark, so the first choice
    assert g.current_title == "Plantain" and log["mode"] == "llm" and log["llm_calls"] == 1 and log["previews"] == 2
    assert "Landmarks (3 known)" in llm.seen[0][0]["content"] and log["ranked"] == ["Plantain", "Southeast Asia"]
    agent2 = build_agent("guide", llm=fake_llm([]), queries=6)   # with lookups a route is found: no LLM call at all
    g2 = WikiRaceGame(graph, START, TARGET)
    agent2.reset(g2)
    while not g2.done:
        assert agent2.act(g2)["llm_calls"] == 0
    assert g2.status == "completed"


def test_guide_bridges_are_proposed_by_the_llm_and_checked_by_code(graph, fake_llm):
    from conftest import text
    from wikiagent.agents import build_agent

    g = WikiRaceGame(graph, START, TARGET)
    # Proposed: Eurasia (links to Italy, a landmark), Southeast Asia (links to Eurasia: a bridge once Eurasia is one),
    # Baking (links to no landmark) and a page that does not exist. Banana links to Southeast Asia: a route, no move call.
    llm = fake_llm([text("Southeast Asia\nBaking\nEurasia\nAtlantis")])
    agent = build_agent("guide", llm=llm, queries=0, bridges=10)
    agent.reset(g)
    log = agent.act(g)
    lm = agent._state[id(g)][0]
    assert log["bridges"] == {"proposed": 3, "linked": 2} and log["llm_calls"] == 1 and log["mode"] == "landmark"
    assert lm[g.find_page("Eurasia")] == 2 and lm[g.find_page("Southeast Asia")] == 3 and g.find_page("Baking") not in lm
    while not g.done:
        assert agent.act(g)["llm_calls"] == 0
    assert g.path_titles == ["Banana", "Southeast Asia", "Eurasia", "Italy", "Ferrari"]
    assert agent.config()["bridges"] == 10


def test_guide_aim_looks_up_the_llms_landmarks_first(graph, fake_llm):
    from conftest import text
    from wikiagent.agents import build_agent

    g = WikiRaceGame(graph, START, TARGET)
    links = {c.title: c.index for c in g.candidates()}
    agent = build_agent("guide", llm=fake_llm([text(f"LOOKUP: L2\nLINKS: {links['Fruit']}")]), queries=1, aim=True)
    agent.reset(g)
    offered = sorted((p for p in agent._state[id(g)][0] if p != TARGET), key=lambda p: -g.out_degree(p))
    log = agent.act(g)
    prompt = agent.llm.seen[0][0]["content"]
    assert "Landmarks you can look up" in prompt and "L2: " in prompt and agent.config()["aim"] is True
    picked = next(line for line in prompt.splitlines() if line.startswith("L2: "))[4:].split(" (")[0]
    lm, done = agent._state[id(g)]
    assert g.find_page(picked) in done and len(done) == 2 and log["queries"] == 1   # the target and the LLM's pick
    assert g.current_title == "Fruit" and log["mode"] == "llm" and len(offered) == 3


def test_guide_with_recall_counts_every_llm_call(graph, fake_llm):
    from conftest import text
    from wikiagent.agents import build_agent

    g = WikiRaceGame(graph, START, TARGET)
    # Recalled: Ferrari <- Italy (true); Italy <- Eurasia (true); Eurasia <- Southeast Asia (true). Banana links
    # to Southeast Asia, whose next step (Eurasia) is a real link: a checked route, so no ranking call is needed.
    llm = fake_llm([text("Italy"), text("Eurasia"), text("Southeast Asia")])
    agent = build_agent("guide", llm=llm, queries=6, recall=True)
    assert agent.config()["backlinks"] == "recall"
    agent.reset(g)
    log = agent.act(g)
    assert g.current_title == "Southeast Asia" and log["mode"] == "landmark"
    assert log["llm_calls"] == 3 and log["input_tokens"] == 30 and len(log["recall"]) == 3
    while not g.done:
        assert agent.act(g)["llm_calls"] == 0
    assert g.path_titles == ["Banana", "Southeast Asia", "Eurasia", "Italy", "Ferrari"]


def test_guide_no_revisit_takes_an_unvisited_link_over_the_llms_visited_pick(graph, fake_llm):
    from conftest import text
    from wikiagent.agents import build_agent

    # No lookups: the landmarks are Italy, Car and Racing, none linked from Banana or Plantain. The LLM goes to
    # Plantain, then names only Banana (visited) although Plantain also shows Fruit (unvisited).
    at_banana, at_plantain = WikiRaceGame(graph, START, TARGET), WikiRaceGame(graph, 1, TARGET)
    answers = [f"{idx(at_banana, 'Plantain')}", f"{idx(at_plantain, 'Banana')}"]
    moved = {}
    for no_revisit in (False, True):
        g = WikiRaceGame(graph, START, TARGET)
        agent = build_agent("guide", llm=fake_llm([text(a) for a in answers]), queries=0, no_revisit=no_revisit)
        agent.reset(g)
        agent.act(g)
        log = agent.act(g)
        moved[no_revisit] = (g.current_title, log["mode"])
        assert ("no_revisit" in agent.config()) == no_revisit
    assert moved == {False: ("Banana", "llm"), True: ("Fruit", "hub")}
    # Every shown link visited (Banana twice, Fruit once): the least-visited one, not the LLM's pick.
    for no_revisit, expected in ((False, "Banana"), (True, "Fruit")):
        g = WikiRaceGame(graph, START, TARGET)
        for title in ("Plantain", "Banana", "Fruit", "Plantain"):
            g.click_title(title)
        agent = build_agent("guide", llm=fake_llm([text(f"{idx(g, 'Banana')}")]), queries=0, no_revisit=no_revisit)
        agent.reset(g)
        agent.act(g)
        assert g.current_title == expected
