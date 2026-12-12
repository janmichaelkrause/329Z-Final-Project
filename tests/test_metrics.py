import json

from conftest import START, TARGET

from wikiagent.env import WikiRaceGame
from wikiagent.metrics import failure_category, pairwise, table
from wikiagent.tools import memory_summary


def test_backtrack_is_not_a_revisit_or_loop(graph):
    g = WikiRaceGame(graph, START, TARGET)
    g.click_title("Banana bread")
    g.click_title("Baking")
    g.backtrack("Banana")
    assert g.revisits == 0 and g.max_click_visits == 1
    assert g.visit_counts[START] == 2  # still marked visited for the agent
    assert "WARNING" not in memory_summary(g)  # no loop warning right after a deliberate backtrack

    g.click_title("Banana bread")  # clicking back into a visited page is a real revisit
    assert g.revisits == 1 and g.max_click_visits == 2


def test_loop_warning_after_clicking_back(graph):
    g = WikiRaceGame(graph, START, TARGET)
    g.click_title("Plantain")
    g.click_title("Banana")
    assert "WARNING" in memory_summary(g) and "Banana (x2)" in memory_summary(g)


def test_best_dist_tracking(graph):
    g = WikiRaceGame(graph, START, TARGET)  # Banana is 4 away
    g.click_title("Banana bread")           # 5
    assert g.best_dist == 4 and g.best_dist_step == 0
    g.backtrack("Banana")
    g.click_title("Southeast Asia")         # 3
    assert g.best_dist == 3 and g.best_dist_step == 3


def test_failure_categories():
    base = {"status": "failed", "fail_reason": "step_limit", "steps": 30, "max_visits": 2, "best_dist_step": 25}
    assert failure_category({**base, "status": "completed"}) is None
    assert failure_category({**base, "fail_reason": "error: Boom", "max_visits": 5}) == "error"
    assert failure_category({**base, "max_visits": 3, "best_dist_step": 5}) == "loop"  # loop wins over dead_end
    assert failure_category({**base, "best_dist_step": 20}) == "dead_end"  # stuck for 10 moves
    assert failure_category({**base, "best_dist_step": 21}) == "step_limit"
    old = {k: v for k, v in base.items() if k != "best_dist_step"}  # logs from before best_dist_step existed
    assert failure_category(old) == "step_limit"


def _write_run(d, agent, games):
    """games: {game_id: (status, steps, shortest)}"""
    (d / "hard").mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"agent": agent}))
    for gid, (status, steps, sp) in games.items():
        r = {"type": "result", "split": "hard", "game_id": gid, "status": status, "fail_reason": None,
             "steps": steps, "shortest_path_len": sp, "revisits": 0, "max_visits": 1, "best_dist_step": steps}
        (d / "hard" / f"game_{gid:03d}.jsonl").write_text(json.dumps(r) + "\n")


def test_path_ratio_on_commonly_solved_games(tmp_path):
    # A solves both games (one efficiently, one with a long detour); B solves only the first.
    _write_run(tmp_path / "a", "random", {0: ("completed", 4, 4), 1: ("completed", 10, 2)})
    _write_run(tmp_path / "b", "greedy", {0: ("completed", 8, 4), 1: ("failed", 30, 2)})

    _, rows = table([tmp_path / "a", tmp_path / "b"])
    a, b = rows
    assert a["path_ratio_median"] == 3.0 and b["path_ratio_median"] == 2.0  # own wins: A looks worse
    assert a["path_ratio_common"] == 1.0 and b["path_ratio_common"] == 2.0  # same games: A is better
    assert a["n_common"] == b["n_common"] == 1

    _, pr = pairwise([tmp_path / "a", tmp_path / "b"])
    assert pr == [{"a": "random", "b": "greedy:None", "split": "hard", "n": 2, "both": 1, "only_a": 1,
                   "only_b": 0, "neither": 0, "p_mcnemar": 1.0, "ratio_a": 1.0, "ratio_b": 2.0}]


def test_duplicate_methods_get_run_names(tmp_path):
    # A classmate's rerun of the same method must be distinguishable from the committed run.
    _write_run(tmp_path / "ours", "greedy", {0: ("completed", 4, 4)})
    _write_run(tmp_path / "my_greedy", "greedy", {0: ("failed", 30, 4)})
    md, rows = table([tmp_path / "ours", tmp_path / "my_greedy"])
    assert [r["method"] for r in rows] == ["greedy:None [ours]", "greedy:None [my_greedy]"]
    _, pr = pairwise([tmp_path / "ours", tmp_path / "my_greedy"])
    assert pr[0]["a"] == "greedy:None [ours]" and pr[0]["only_a"] == 1


def test_mcnemar_p():
    from wikiagent.metrics import mcnemar_p

    assert mcnemar_p(0, 0) == 1.0
    assert abs(mcnemar_p(1, 4) - 0.375) < 1e-9  # the planning-vs-tools medium comparison in the midway report
    assert mcnemar_p(0, 10) < 0.01
