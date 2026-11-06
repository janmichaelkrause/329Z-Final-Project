import pytest
from conftest import START, TARGET

from wikiagent.env import InvalidAction, WikiRaceGame


def test_shortest_path_and_click(graph):
    g = WikiRaceGame(graph, START, TARGET)
    assert g.shortest_path_len == 4
    assert g.shortest_path_titles() == ["Banana", "Southeast Asia", "Eurasia", "Italy", "Ferrari"]
    titles = [c.title for c in g.candidates()]
    g.click(titles.index("Southeast Asia"))
    assert g.current_title == "Southeast Asia" and g.steps == 1 and not g.done


def test_reach_target(graph):
    g = WikiRaceGame(graph, START, TARGET)
    for t in ["Southeast Asia", "Eurasia", "Italy", "Ferrari"]:
        g.click_title(t)
    assert g.status == "completed" and g.steps == 4


def test_backtrack_costs_a_move_and_is_logged(graph):
    g = WikiRaceGame(graph, START, TARGET)
    g.click_title("Banana bread")
    g.click_title("Baking")
    assert g.backtrack_options() == ["Banana bread", "Banana"]
    m = g.backtrack("Banana")
    assert m.kind == "backtrack" and m.revisit and g.steps == 3
    assert g.current_title == "Banana" and g.title(g.backtracked_from[0]) == "Baking"
    with pytest.raises(InvalidAction):
        g.backtrack("Italy")  # never visited


def test_invalid_click_does_not_use_a_move(graph):
    g = WikiRaceGame(graph, START, TARGET)
    with pytest.raises(InvalidAction):
        g.click(99)
    assert g.steps == 0


def test_step_limit(graph):
    g = WikiRaceGame(graph, START, TARGET, max_steps=3)
    g.click_title("Plantain")
    g.click_title("Banana")
    g.click_title("Plantain")
    assert g.status == "failed" and g.fail_reason == "step_limit"
    assert g.revisits == 2 and max(g.visit_counts.values()) == 2


def test_candidate_cap_keeps_closest_links(graph):
    # Benchmark rule: with more links than max_choices, keep those closest to the target.
    g = WikiRaceGame(graph, START, TARGET, max_choices=1)
    assert [c.title for c in g.candidates()] == ["Southeast Asia"]
