import json

from conftest import START, TARGET

import wikiagent.runner as runner
from wikiagent.agents import GreedyEmbeddingAgent, RandomAgent
from wikiagent.embeddings import HashEmbedder
from wikiagent.metrics import failure_category, table


def test_run_many_logs_and_summarizes(graph, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "load_split", lambda split: [(START, TARGET), (9, TARGET), (7, TARGET)])
    agent = GreedyEmbeddingAgent(HashEmbedder())
    run_dir = tmp_path / "greedy_hash"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps(agent.config()))

    results = runner.run_many(agent, graph, {"hard": [0, 1, 2]}, run_dir, max_steps=10)
    assert len(results) == 3
    lines = (run_dir / "hard" / "game_001.jsonl").read_text().splitlines()
    head, last = json.loads(lines[0]), json.loads(lines[-1])
    assert head["type"] == "game" and head["target"] == "Ferrari"
    assert last["type"] == "result" and last["status"] == "completed" and last["steps"] == 1

    # Resume: nothing is re-run.
    again = runner.run_many(agent, graph, {"hard": [0, 1, 2]}, run_dir, max_steps=10)
    assert len(again) == 3

    md, rows = table([run_dir])
    assert "greedy:hash" in md and rows[0]["n"] == 3


def test_failure_categories(graph, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "load_split", lambda split: [(START, TARGET)])
    r = runner.run_game(RandomAgent(0), graph, "hard", 0, None, max_steps=2)
    assert r["status"] == "failed" and failure_category(r) == "step_limit"
    assert failure_category({**r, "max_visits": 4}) == "loop"
    assert failure_category({**r, "fail_reason": "error: Boom"}) == "error"
