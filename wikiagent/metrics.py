"""Aggregate trajectory logs into the metrics from the proposal.

Per run and split:
    success rate, path length ratio (steps / shortest path), revisits per game (clicks only),
    backtracks per game, share of moves that got closer to the target, tokens and cost per game,
    and a failure breakdown (loop / dead_end / step_limit / error).

Path ratio is only defined on solved games, so comparing medians over each method's own wins
favors methods that only solve easy games. `table` therefore also reports the ratio over the
games solved by every run in the table, and `pairwise` over the games both of two runs solved.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import yaml

from .runner import read_result

PRICING_FILE = Path(__file__).resolve().parent.parent / "configs" / "pricing.yaml"
LOOP_VISITS = 3    # some page entered by a click >= 3 times
STUCK_MOVES = 10   # no new closest distance to the target in the last 10 moves


def failure_category(r: dict) -> str | None:
    """Why a failed game failed. Checked in this order:

    error       the agent or API raised
    gave_up     a human player quit
    loop        the agent clicked into the same page LOOP_VISITS+ times (backtracks don't count)
    dead_end    not looping, but stuck: the closest distance to the target was last improved
                STUCK_MOVES or more moves before the end
    step_limit  still making progress when the moves ran out
    """
    if r["status"] == "completed":
        return None
    reason = str(r.get("fail_reason") or "")
    if reason.startswith("error"):
        return "error"
    if reason == "gave_up":
        return "gave_up"
    if r.get("max_visits", 1) >= LOOP_VISITS:
        return "loop"
    if "best_dist_step" in r and r["steps"] - r["best_dist_step"] >= STUCK_MOVES:
        return "dead_end"
    return "step_limit"


def mcnemar_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test: binomial test of the discordant pairs against 50/50."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    from scipy.stats import binomtest

    return float(binomtest(only_a, n, 0.5).pvalue)


def game_key(r: dict) -> tuple[str, int]:
    return (r["split"], r["game_id"])


def path_ratio(r: dict) -> float:
    return r["steps"] / max(r["shortest_path_len"], 1)


def solved(results: list[dict]) -> dict[tuple[str, int], dict]:
    return {game_key(r): r for r in results if r["status"] == "completed"}


def load_pricing() -> dict:
    if PRICING_FILE.exists():
        return yaml.safe_load(PRICING_FILE.read_text()) or {}
    return {}


def load_run(run_dir: Path) -> tuple[dict, list[dict]]:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    results = [r for f in sorted(run_dir.glob("*/game_*.jsonl")) if (r := read_result(f))]
    return cfg, results


def cost(r: dict, model: str | None, pricing: dict) -> float | None:
    """Provider-reported cost if the log has it (OpenRouter), else tokens x configs/pricing.yaml."""
    if r.get("cost_usd") is not None:
        return r["cost_usd"]
    p = pricing.get(model) if model else None
    if not p:
        return None
    return (r.get("input_tokens", 0) * p["input_per_mtok"] + r.get("output_tokens", 0) * p["output_per_mtok"]) / 1e6


def summarize(results: list[dict], model: str | None = None, pricing: dict | None = None) -> dict:
    pricing = pricing if pricing is not None else load_pricing()
    n = len(results)
    if n == 0:
        return {"n": 0}
    wins = [r for r in results if r["status"] == "completed"]
    total_moves = sum(r["steps"] for r in results) or 1
    fails = [failure_category(r) for r in results]
    costs = [cost(r, model, pricing) for r in results]
    return {
        "n": n,
        "success": len(wins) / n,
        "path_ratio_median": median(path_ratio(r) for r in wins) if wins else None,
        "steps_mean_success": mean(r["steps"] for r in wins) if wins else None,
        "revisits_mean": mean(r["revisits"] for r in results),
        "backtracks_mean": mean(r.get("backtracks", 0) for r in results),
        "progress_share": sum(r.get("progress_moves", 0) for r in results) / total_moves,
        "tokens_mean": mean(r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in results),
        "llm_calls_mean": mean(r.get("llm_calls", 0) for r in results),
        "cost_mean": mean(costs) if all(c is not None for c in costs) else None,
        "fail_loop": fails.count("loop"),
        "fail_dead_end": fails.count("dead_end"),
        "fail_step_limit": fails.count("step_limit"),
        "fail_error": fails.count("error"),
        "fail_gave_up": fails.count("gave_up"),
    }


def label(cfg: dict) -> str:
    agent = cfg.get("agent", "?")
    if agent in ("bare", "tool"):
        s = f"{agent}:{cfg.get('model')}"
        if agent == "tool":
            s += f"[{','.join(cfg.get('tools', [])) or 'none'}]"
        return s
    if agent == "greedy":
        pol = cfg.get("policy", "sim")
        return f"greedy:{cfg.get('embedder')}" + (f"[{pol}{cfg.get('tau', '')}]" if pol != "sim" else "")
    if agent == "human":
        return f"human:{cfg.get('player')}"
    if cfg.get("choice_rule"):
        return f"{agent}[{cfg['choice_rule']}]"
    return agent


def labels(run_dirs: list[Path], cfgs: list[dict]) -> list[str]:
    """Method labels, with the run folder name appended when two runs would share a label."""
    base = [label(c) for c in cfgs]
    return [f"{b} [{Path(d).name}]" if base.count(b) > 1 else b for b, d in zip(base, run_dirs)]


def table(run_dirs: list[Path]) -> tuple[str, list[dict]]:
    """Markdown table with one row per (run, split), plus the raw rows for CSV export."""
    runs = [(Path(d), *load_run(d)) for d in run_dirs]
    names = dict(zip((d for d, _, _ in runs), labels([d for d, _, _ in runs], [c for _, c, _ in runs])))
    rows = []
    for split in ("easy", "medium", "hard"):
        per_run = [(d, cfg, [r for r in results if r["split"] == split]) for d, cfg, results in runs]
        per_run = [x for x in per_run if x[2]]
        # Games solved by every run that played this split.
        common = set.intersection(*(set(solved(rs)) for _, _, rs in per_run)) if per_run else set()
        for d, cfg, rs in per_run:
            wins = solved(rs)
            rows.append({"run": d.name, "method": names[d], "split": split,
                         **summarize(rs, cfg.get("model")),
                         "path_ratio_common": median(path_ratio(wins[k]) for k in common) if common else None,
                         "n_common": len(common)})

    def fmt(v, pct=False, nd=2):
        if v is None:
            return "n/a"
        return f"{100 * v:.0f}%" if pct else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))

    head = ["method", "split", "n", "success", "path ratio (own wins)", "path ratio (all solved)", "revisits",
            "backtracks", "progress", "tokens/game", "cost/game", "fails (loop/dead/limit/err)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join([
            r["method"], r["split"], str(r["n"]), fmt(r["success"], pct=True), fmt(r["path_ratio_median"]),
            f"{fmt(r['path_ratio_common'])} (n={r['n_common']})",
            fmt(r["revisits_mean"], nd=1), fmt(r["backtracks_mean"], nd=1), fmt(r["progress_share"], pct=True),
            f"{r['tokens_mean']:.0f}", "n/a" if r["cost_mean"] is None else f"${r['cost_mean']:.3f}",
            f"{r['fail_loop']}/{r['fail_dead_end']}/{r['fail_step_limit']}/{r['fail_error']}",
        ]) + " |")
    return "\n".join(lines), rows


def pairwise(run_dirs: list[Path]) -> tuple[str, list[dict]]:
    """Every pair of runs, per split, on the games both played.

    Reports who solved what, an exact McNemar test on the discordant pairs ("only A" vs "only B"),
    and the median path ratio of each run on the games both solved.
    """
    loaded = [load_run(d) for d in run_dirs]
    runs = [(name, {game_key(r): r for r in results})
            for name, (_, results) in zip(labels(run_dirs, [c for c, _ in loaded]), loaded)]
    rows = []
    for (la, ra), (lb, rb) in combinations(runs, 2):
        for split in ("easy", "medium", "hard"):
            keys = [k for k in ra if k in rb and k[0] == split]
            if not keys:
                continue
            wa = {k for k in keys if ra[k]["status"] == "completed"}
            wb = {k for k in keys if rb[k]["status"] == "completed"}
            both = wa & wb
            rows.append({
                "a": la, "b": lb, "split": split, "n": len(keys),
                "both": len(both), "only_a": len(wa - wb), "only_b": len(wb - wa),
                "neither": len(keys) - len(wa | wb),
                "p_mcnemar": mcnemar_p(len(wa - wb), len(wb - wa)),
                "ratio_a": median(path_ratio(ra[k]) for k in both) if both else None,
                "ratio_b": median(path_ratio(rb[k]) for k in both) if both else None,
            })

    def f(v):
        return "n/a" if v is None else f"{v:.2f}"

    head = ["A", "B", "split", "n", "both solved", "only A", "only B", "neither", "McNemar p", "ratio A", "ratio B"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join([r["a"], r["b"], r["split"], str(r["n"]), str(r["both"]), str(r["only_a"]),
                                        str(r["only_b"]), str(r["neither"]), f"{r['p_mcnemar']:.3f}",
                                        f(r["ratio_a"]), f(r["ratio_b"])]) + " |")
    return "\n".join(lines), rows
