"""Run agents on benchmark games and write one JSONL trajectory per game.

Log layout: results/<run_name>/config.json and results/<run_name>/<split>/game_<id>.jsonl
Each JSONL file has a "game" header line, one "step" line per move, and a final "result" line.

Result fields used for failure analysis (see metrics.failure_category):
    revisits        clicks onto an already-visited page (backtracks excluded)
    max_visits      most times any page was entered by a click (the start page counts once)
    best_dist       closest true distance to the target reached during the game
    best_dist_step  move at which best_dist was first reached (0 = start page)
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .agents import Agent
from .data import SPLITS, load_split
from .env import WikiRaceGame


def game_seed(seed: int, split: str, game_id: int) -> int:
    return seed * 1_000_003 + SPLITS.index(split) * 100_003 + game_id


def read_result(path: Path) -> dict | None:
    """The final 'result' line of a trajectory file, or None if the game did not finish."""
    if not path.exists():
        return None
    lines = path.read_text().strip().splitlines()
    if not lines:
        return None
    last = json.loads(lines[-1])
    return last if last.get("type") == "result" else None


def run_game(
    agent: Agent,
    graph,
    split: str,
    game_id: int,
    out_file: Path | None = None,
    max_steps: int = 30,
    max_choices: int = 50,
    seed: int = 0,
    verbose: bool = False,
    choice_rule: str = "closest",
) -> dict:
    start, target = load_split(split)[game_id]
    game = WikiRaceGame(
        graph, start, target, max_steps=max_steps, max_choices=max_choices,
        seed=game_seed(seed, split, game_id), game_id=game_id, split=split, choice_rule=choice_rule,
    )
    agent.reset(game)
    records = [{
        "type": "game", "split": split, "game_id": game_id,
        "start": game.current_title, "target": game.target_title,
        "shortest_path_len": game.shortest_path_len, "shortest_path": game.shortest_path_titles(),
        **agent.config(),
    }]
    if verbose:
        print(f"[{split} #{game_id}] {game.current_title} -> {game.target_title} (shortest {game.shortest_path_len})")

    totals = {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0, "tool_calls": 0}
    cost_usd = None  # summed from provider-reported costs; stays None if the provider reports none
    think_time = None  # human players only
    info: dict = {}
    t0 = time.time()
    while not game.done:
        n_links = len(game.candidates())
        n_moves = game.steps
        try:
            info = agent.act(game)
        except Exception as e:
            game.fail(f"error: {type(e).__name__}: {e}")
            if verbose:
                print(f"  ERROR {type(e).__name__}: {e}")
            break
        if game.steps == n_moves:  # the agent ended the game without moving (e.g. a human gave up)
            break
        m = game.moves[-1]
        for k in ("input_tokens", "output_tokens", "llm_calls"):
            totals[k] += int(info.get(k, 0))
        totals["tool_calls"] += len(info.get("tool_calls", []))
        if info.get("cost") is not None:
            cost_usd = (cost_usd or 0.0) + float(info["cost"])
        if "think_time" in info:
            think_time = (think_time or 0.0) + float(info["think_time"])
        records.append({
            "type": "step", "step": m.step, "kind": m.kind,
            "from": game.title(m.from_id), "to": game.title(m.to_id),
            "dist_before": m.dist_before, "dist_after": m.dist_after,
            "revisit": m.revisit, "n_links": n_links, "agent": info,
        })
        if verbose:
            arrow = "<-" if m.kind == "backtrack" else "->"
            tools = [c["name"] for c in info.get("tool_calls", [])[:-1]]
            extra = f"  tools: {', '.join(tools)}" if tools else ""
            rev = " [revisit]" if m.revisit and m.kind == "click" else ""
            print(f"  {m.step:2d} {arrow} {game.title(m.to_id)}  (dist {m.dist_after:.0f}){rev}{extra}")

    result = {
        "type": "result", "split": split, "game_id": game_id,
        "status": game.status, "fail_reason": game.fail_reason,
        "steps": game.steps, "shortest_path_len": game.shortest_path_len,
        "revisits": game.revisits, "backtracks": sum(m.kind == "backtrack" for m in game.moves),
        "max_visits": game.max_click_visits,
        "final_dist": game.dist(game.current_id),
        "best_dist": game.best_dist,
        "best_dist_step": game.best_dist_step,
        "progress_moves": sum(m.dist_after < m.dist_before for m in game.moves),
        "wall_time": round(time.time() - t0, 2),
        "path": game.path_titles,
        **totals,
        "cost_usd": cost_usd,
        **({"think_time": round(think_time, 1)} if think_time is not None else {}),
        **({"n_plans": info.get("plan", {}).get("n_plans")} if "plan" in info else {}),
    }
    records.append(result)
    if verbose:
        print(f"  => {game.status}{' (' + game.fail_reason + ')' if game.fail_reason else ''} in {game.steps} moves")
    if out_file is not None:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w") as f:
            for r in records:
                f.write(json.dumps(r, default=_json_default) + "\n")
    return result


def run_many(
    agent: Agent,
    graph,
    games: dict[str, list[int]],
    run_dir: Path,
    workers: int = 1,
    resume: bool = True,
    progress: bool = True,
    **game_kwargs,
) -> list[dict]:
    """Run every (split, game_id). With resume, games that already finished without an error are skipped."""
    jobs, results = [], []
    for split, ids in games.items():
        for gid in ids:
            out = run_dir / split / f"game_{gid:03d}.jsonl"
            prev = read_result(out) if resume else None
            if prev and not str(prev.get("fail_reason") or "").startswith("error"):
                results.append(prev)
            else:
                jobs.append((split, gid, out))

    print(f"{len(results)} games already done, {len(jobs)} to run -> {run_dir}")
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None
    if tqdm is None or not progress:
        tqdm = lambda x, **_: x  # noqa: E731

    def _one(job):
        split, gid, out = job
        return run_game(agent, graph, split, gid, out, **game_kwargs)

    if workers <= 1:
        for job in tqdm(jobs):
            results.append(_one(job))
    else:
        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(_one, j) for j in jobs]
            for f in tqdm(as_completed(futs), total=len(futs)):
                results.append(f.result())
    return results


def config_conflict(run_dir: Path, cfg: dict) -> dict:
    """Settings that differ from the config.json of an existing run (ignoring the game selection).

    Resuming into a folder written with different settings would silently mix two configurations.
    """
    f = Path(run_dir) / "config.json"
    if not f.exists():
        return {}
    old = json.loads(f.read_text())
    keys = (set(old) | set(cfg)) - {"games"}
    return {k: (old.get(k), cfg.get(k)) for k in sorted(keys) if old.get(k) != cfg.get(k)}


def _json_default(o):
    try:
        import numpy as np

        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
    except ImportError:
        pass
    return str(o)
