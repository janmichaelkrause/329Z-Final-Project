"""Aggregate trajectory logs into the metrics from the proposal.

Per run and split:
    success rate, path length ratio (steps / shortest path, successes only),
    revisits per game, backtracks per game, share of moves that got closer to the target,
    tokens and cost per game, and a failure breakdown (loop / step_limit / error).
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, median

import yaml

from .runner import read_result

PRICING_FILE = Path(__file__).resolve().parent.parent / "configs" / "pricing.yaml"
LOOP_VISITS = 3  # a failed game where some page was visited >= 3 times counts as a loop failure


def failure_category(r: dict) -> str | None:
    if r["status"] == "completed":
        return None
    reason = str(r.get("fail_reason") or "")
    if reason.startswith("error"):
        return "error"
    if r.get("max_visits", 1) >= LOOP_VISITS:
        return "loop"
    return "step_limit"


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
        "path_ratio_median": median(r["steps"] / max(r["shortest_path_len"], 1) for r in wins) if wins else None,
        "steps_mean_success": mean(r["steps"] for r in wins) if wins else None,
        "revisits_mean": mean(r["revisits"] for r in results),
        "backtracks_mean": mean(r.get("backtracks", 0) for r in results),
        "progress_share": sum(r.get("progress_moves", 0) for r in results) / total_moves,
        "tokens_mean": mean(r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in results),
        "llm_calls_mean": mean(r.get("llm_calls", 0) for r in results),
        "cost_mean": mean(costs) if all(c is not None for c in costs) else None,
        "fail_loop": fails.count("loop"),
        "fail_step_limit": fails.count("step_limit"),
        "fail_error": fails.count("error"),
    }


def label(cfg: dict) -> str:
    agent = cfg.get("agent", "?")
    if agent in ("bare", "tool"):
        s = f"{agent}:{cfg.get('model')}"
        if agent == "tool":
            s += f"[{','.join(cfg.get('tools', [])) or 'none'}]"
        return s
    if agent == "greedy":
        return f"greedy:{cfg.get('embedder')}"
    return agent


def table(run_dirs: list[Path]) -> tuple[str, list[dict]]:
    """Markdown table with one row per (run, split), plus the raw rows for CSV export."""
    rows = []
    for d in run_dirs:
        cfg, results = load_run(d)
        for split in ("easy", "medium", "hard"):
            rs = [r for r in results if r["split"] == split]
            if rs:
                rows.append({"run": Path(d).name, "method": label(cfg), "split": split,
                             **summarize(rs, cfg.get("model"))})

    def fmt(v, pct=False, nd=2):
        if v is None:
            return "n/a"
        return f"{100 * v:.0f}%" if pct else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))

    head = ["method", "split", "n", "success", "path ratio", "revisits", "backtracks", "progress",
            "tokens/game", "cost/game", "fails (loop/limit/err)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join([
            r["method"], r["split"], str(r["n"]), fmt(r["success"], pct=True), fmt(r["path_ratio_median"]),
            fmt(r["revisits_mean"], nd=1), fmt(r["backtracks_mean"], nd=1), fmt(r["progress_share"], pct=True),
            f"{r['tokens_mean']:.0f}", "n/a" if r["cost_mean"] is None else f"${r['cost_mean']:.3f}",
            f"{r['fail_loop']}/{r['fail_step_limit']}/{r['fail_error']}",
        ]) + " |")
    return "\n".join(lines), rows
