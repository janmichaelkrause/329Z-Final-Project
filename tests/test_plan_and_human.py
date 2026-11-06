import json

from conftest import START, TARGET, call

import wikiagent.runner as runner
from wikiagent.agents import HumanAgent, ToolAgent, parse_tools
from wikiagent.agents.tool_agent import PLAN_STALE
from wikiagent.env import WikiRaceGame
from wikiagent.metrics import failure_category


def idx(game, title):
    return next(c.index for c in game.candidates() if c.title == title)


def test_parse_tools():
    assert parse_tools("all") == ("memory", "backtrack", "rank", "read", "lookahead")
    assert parse_tools("all,plan")[-1] == "plan" and parse_tools("none") == ()
    assert parse_tools("memory,plan") == ("memory", "plan")


def test_plan_required_before_first_move(graph, fake_llm):
    g = WikiRaceGame(graph, START, TARGET)
    sea = idx(g, "Southeast Asia")
    llm = fake_llm([
        call("click_link", "a", index=sea),  # blocked: no plan yet, costs no move
        call("set_plan", "b", route=["Southeast Asia", "Eurasia", "Italy", "Ferrari"]),
        call("click_link", "c", index=sea),
    ])
    agent = ToolAgent(llm, None, tools=("memory", "plan"))
    agent.reset(g)
    assert "none yet" in agent.observation(g)
    log = agent.act(g)
    assert g.steps == 1 and g.current_title == "Southeast Asia"
    assert log["tool_calls"][0].get("error") and "set_plan" in log["tool_calls"][0]["result"]
    assert log["plan"] == {"route": ["Southeast Asia", "Eurasia", "Italy", "Ferrari"], "next": 0, "n_plans": 1}

    obs = agent.observation(g)  # arriving on a waypoint advances the plan; the next one is tagged in the links
    assert "Southeast Asia (reached) -> [next: Eurasia]" in obs and "Eurasia [plan]" in obs


def test_stale_plan_forces_replan(graph, fake_llm):
    g = WikiRaceGame(graph, START, TARGET, max_steps=30)
    agent = ToolAgent(fake_llm([call("set_plan", route=["Italy", "Ferrari"])]), None, tools=("plan",))
    agent.reset(g)
    agent._run_info_tool(g, "set_plan", {"route": ["Italy", "Ferrari"]})
    while g.steps < PLAN_STALE or g.current_title != "Banana":  # wander without reaching a waypoint
        g.click_title("Plantain" if g.current_title == "Banana" else "Banana")
    assert agent.plan_state(g).needs_plan(g)
    assert f"not reached a new waypoint in {g.steps} moves" in agent.observation(g)

    llm = fake_llm([call("click_link", "a", index=0), call("set_plan", "b", route=["Southeast Asia", "Ferrari"]),
                    call("click_link", "c", index=idx(g, "Southeast Asia"))])
    agent.llm = llm
    log = agent.act(g)
    assert [c["name"] for c in log["tool_calls"]] == ["click_link", "set_plan", "click_link"]
    assert log["plan"]["n_plans"] == 2 and g.current_title == "Southeast Asia"


def test_plan_state_is_per_game(graph, fake_llm):
    agent = ToolAgent(fake_llm([]), None, tools=("plan",))
    g1, g2 = WikiRaceGame(graph, START, TARGET), WikiRaceGame(graph, START, TARGET)
    agent.reset(g1), agent.reset(g2)
    agent._run_info_tool(g1, "set_plan", {"route": "Italy -> Ferrari"})  # string routes are tolerated
    assert agent.plan_state(g1).route == ["Italy", "Ferrari"] and agent.plan_state(g2).route == []


def scripted(inputs):
    it, out = iter(inputs), []
    return (lambda prompt="": next(it)), out.append, out


def test_human_clicks_backtracks_and_filters(graph):
    g = WikiRaceGame(graph, START, TARGET)
    inp, prn, out = scripted(["hello", "99", "f bread", str(idx(g, "Banana bread")), "b", str(idx(g, "Southeast Asia"))])
    h = HumanAgent(input_fn=inp, print_fn=prn, allow_read=False)
    h.reset(g)
    assert "choice" in h.act(g) and g.current_title == "Banana bread"  # bad input and filter cost no move
    assert any("Didn't understand" in o for o in out) and any("out of range" in o for o in out)
    assert h.act(g)["backtrack"] == "Banana" and g.moves[-1].kind == "backtrack"
    h.act(g)
    assert g.current_title == "Southeast Asia" and g.steps == 3


def test_human_give_up_is_logged(graph, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "load_split", lambda split: [(START, TARGET)])
    inp, prn, _ = scripted([str(1), "q"])
    r = runner.run_game(HumanAgent(input_fn=inp, print_fn=prn), graph, "hard", 0, tmp_path / "g.jsonl")
    assert r["status"] == "failed" and r["fail_reason"] == "gave_up" and r["steps"] == 1
    assert failure_category(r) == "gave_up" and "think_time" in r
    assert json.loads((tmp_path / "g.jsonl").read_text().splitlines()[-1])["type"] == "result"


def test_config_conflict(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"agent": "tool", "tools": ["memory"], "games": "dev30"}))
    assert runner.config_conflict(tmp_path, {"agent": "tool", "tools": ["memory"], "games": "0-4"}) == {}
    assert runner.config_conflict(tmp_path, {"agent": "tool", "tools": ["memory", "plan"]}) == {
        "tools": (["memory"], ["memory", "plan"])}
    assert runner.config_conflict(tmp_path / "new", {"agent": "tool"}) == {}
