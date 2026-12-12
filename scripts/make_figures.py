"""Figures and a fact sheet for the report, computed from the run folders in results/.

  python scripts/make_figures.py
writes results/report_figures/facts.md (every number, with game counts and paired tests) and one PNG and
PDF per figure. A run folder that does not exist is skipped and listed at the end of facts.md.
All runs use the random-50 link rule (no distance leak) unless a table says otherwise.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from wikiagent.metrics import load_run, mcnemar_p  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS / "report_figures"

# Models, smallest first, as (run-name id, label).
MODELS = [("qwen-qwen4-35b-a3b", "qwen4-35b-a3b"), ("anthropic-claude-haiku-5.5", "claude-haiku-5.5"),
          ("deepseek-deepseek-v4.1-flash", "deepseek-v4.1-flash"), ("openai-gpt-6-luna", "gpt-6-luna"),
          ("anthropic-claude-sonnet-5.5", "claude-sonnet-5.5"), ("google-gemini-4-hydrogen", "gemini-4-hydrogen"),
          ("openai-gpt-6-sol", "gpt-6-sol")]
LUNA = "openai-gpt-6-luna"
BUDGETS = [0, 1, 2, 3, 6, 12, 24]

# Colors follow the agent across every figure (validated: categorical slots 1, 2, 3 and 7; blue ordinal ramp).
GUIDE, SCRIPT, BARE, RECALL = "#257de0", "#f47230", "#00b894", "#6a4ce2"
RAMP = ["#84b9f3", "#257de0", "#0f4a96"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

_runs: dict[str, dict] = {}
missing: set[str] = set()


def run(name: str) -> dict:
    """{(split, game_id): result} of a run folder ({} if it does not exist)."""
    if name not in _runs:
        d = RESULTS / name
        _runs[name] = {(r["split"], r["game_id"]): r for r in load_run(d)[1]} if d.exists() else {}
        if not _runs[name]:
            missing.add(name)
    return _runs[name]


def keys(name: str, split: str) -> list:
    return sorted(k for k in run(name) if k[0] == split)


def solved(name: str, ks) -> set:
    return {k for k in ks if run(name)[k]["status"] == "completed"}


def rate(name: str, split: str, ks=None):
    """(success %, games) on the given games, by default every game of the split in the run."""
    ks = keys(name, split) if ks is None else [k for k in ks if k in run(name)]
    return (100 * len(solved(name, ks)) / len(ks), len(ks)) if ks else (None, 0)


def paired(a: str, b: str, split: str) -> str:
    """Games won only by A vs only by B on the games both played, with the exact McNemar p."""
    ks = [k for k in keys(a, split) if k in run(b)]
    if not ks:
        return "-"
    A, B = solved(a, ks), solved(b, ks)
    return f"{len(A - B)} vs {len(B - A)} (p = {mcnemar_p(len(A - B), len(B - A)):.2g}, n = {len(ks)})"


def usage(name: str, split: str) -> str:
    rs = [run(name)[k] for k in keys(name, split)]
    if not rs:
        return "-"
    calls = sum(r.get("llm_calls", 0) for r in rs) / len(rs)
    cost = sum(r.get("cost_usd") or 0 for r in rs)
    return f"{calls:.1f} calls/game, ${cost:.2f}"


def pct(name: str, split: str, ks=None) -> str:
    v, n = rate(name, split, ks)
    return "-" if v is None else f"{v:.0f}% ({n})"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def q(prefix: str, budget: int, suffix: str = "random50_s0", default: int = 6) -> str:
    """Run name at a lookup budget: the q suffix is left out at the default budget."""
    return f"{prefix}_{'' if budget == default else f'q{budget}_'}{suffix}".replace("__", "_")


def guide(model: str = LUNA, extra: str = "", budget: int = 6, seed: int = 0, rule: str = "random50") -> str:
    parts = ["guide", model, "rlow", extra, "dive", f"q{budget}" if budget != 6 else "", rule, f"s{seed}"]
    return "_".join(p for p in parts if p)


def script(budget: int = 6, seed: int = 0, search: str = "dive", rule: str = "random50") -> str:
    return "_".join(p for p in ["landmark", search, f"q{budget}" if budget != 6 else "", rule, f"s{seed}"] if p)


# Run names of the final agent's variants (the switch goes before "dive" or after it, as run_eval builds it).
def guide_norev(budget: int = 6, seed: int = 0) -> str:
    return "_".join(p for p in ["guide", LUNA, "rlow", "dive", "norev", f"q{budget}" if budget != 6 else "",
                                "random50", f"s{seed}"] if p)


def style(ax, ylabel="Games solved (%)"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 105)
    ax.set_ylabel(ylabel, color=INK2, fontsize=8)


def bars(ax, groups: list[str], series: list[tuple[str, str, list]], width=0.8):
    """Grouped bars with a value on each bar. series: (label, color, values; None = no bar)."""
    n = len(series)
    w = width / n
    for i, (label, color, vals) in enumerate(series):
        xs = [g + (i - (n - 1) / 2) * w for g in range(len(groups))]
        labeled = False
        for x, v in zip(xs, vals):
            if v is None:
                continue
            ax.bar(x, v, w * 0.92, color=color, label=None if labeled else label)
            labeled = True
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(groups)), groups, color=INK)


def save(fig, name: str):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def legend(ax, **kw):
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    ax.legend(seen.values(), seen.keys(), frameon=False, fontsize=7, labelcolor=INK2, **kw)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Facts for the report", "",
          "Generated by `scripts/make_figures.py` from the run folders in `results/`. Success is the share of games "
          "solved within 30 moves; (n) is the number of games. Paired tests: games solved only by A vs only by B on "
          "the same games, exact McNemar p. Link rule: random 50 links per page unless stated.", ""]

    # 1. The benchmark's link rule leaks distance information.
    md += ["## 1. The closest-50 link rule leaks distance", ""]
    rows, full = [], {}
    for label, model, splits in (("gpt-6-luna", LUNA, ("easy", "medium", "hard")), ("gpt-6-sol", "openai-gpt-6-sol",
                                                                                    ("medium", "hard"))):
        names = {r: f"bare_{model}_rlow_{suf}s0" for r, suf in (("closest", ""), ("random", "random50_"),
                                                                 ("all", "alllinks_"))}
        for sp in splits:
            common = set(keys(names["closest"], sp))
            for n in names.values():
                common &= set(keys(n, sp))
            vals = [rate(names[r], sp, sorted(common))[0] for r in ("closest", "random", "all")]
            rows.append([f"bare {label}", sp, str(len(common))] + [f"{v:.0f}%" if v is not None else "-" for v in vals]
                        + [paired(names["closest"], names["random"], sp)])
            if model == LUNA:  # closest vs random on every game both played (more games than the three-way set)
                both = sorted(set(keys(names["closest"], sp)) & set(keys(names["random"], sp)))
                full[sp] = (rate(names["closest"], sp, both)[0], rate(names["random"], sp, both)[0], len(both))
    md += [table(["agent", "split", "games (all 3 rules)", "closest 50 (benchmark)", "random 50", "all links",
                  "closest-only vs random-only wins (all shared games)"], rows), "",
           "The closest rule always shows a link that gets closer to the target. All links (nothing hidden, no leak) "
           "stays near random 50, so the drop comes from the leak, not from hiding links.", ""]
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    sps = [s for s in ("easy", "medium", "hard") if s in full]
    bars(ax, [f"{s} ({full[s][2]} games)" for s in sps],
         [("closest 50 (benchmark rule, leaks distance)", INK2, [full[s][0] for s in sps]),
          ("random 50 (no leak)", GUIDE, [full[s][1] for s in sps])], width=0.6)
    style(ax)
    ax.set_title("Bare gpt-6-luna with and without the distance leak", fontsize=9, color=INK, loc="left")
    legend(ax, loc="upper right")
    save(fig, "fig1_leak")

    # 2. Budget curve: the LLM substitutes for backward lookups.
    md += ["## 2. Budget curve (hard split): success vs backward lookups per move", ""]
    curves = {
        "bfs": (lambda b: q(f"tool_{LUNA}_rlow_all+autoexpand+notes", b), lambda b: q("landmark", b)),
        "dive": (lambda b: guide(budget=b), lambda b: script(budget=b)),
    }
    labels = {"bfs": ("LLM + code (tool agent, autoexpand)", "script, no LLM (bfs search)"),
              "dive": ("LLM + code (guide agent)", "script, no LLM (dive search)")}
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
    for ax, (search, (llm_run, scr_run)) in zip(axes, curves.items()):
        rows = []
        ys = {"llm": [], "scr": []}
        for b in BUDGETS:
            a, s = llm_run(b), scr_run(b)
            va, vs = rate(a, "hard")[0], rate(s, "hard")[0]
            ys["llm"].append(va)
            ys["scr"].append(vs)
            rows.append([str(b), pct(a, "hard"), pct(s, "hard"), paired(a, s, "hard"), usage(a, "hard")])
        md += [f"**{search} search**", "", table(["lookups/move", labels[search][0], labels[search][1],
                                                  "LLM-only vs script-only wins", "LLM usage"], rows), ""]
        xs = range(len(BUDGETS))
        for key, color, label in (("llm", GUIDE, labels[search][0]), ("scr", SCRIPT, labels[search][1])):
            pts = [(x, y) for x, y in zip(xs, ys[key]) if y is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=2, marker="o", markersize=4,
                    label=label)
        style(ax, "Hard games solved (%)" if search == "bfs" else "")
        ax.set_xticks(list(xs), [str(b) for b in BUDGETS])
        ax.set_xlabel("Backward lookups per move", color=INK2, fontsize=8)
        ax.set_title(f"{search} search", fontsize=9, color=INK, loc="left")
        legend(ax, loc="lower right")
    save(fig, "fig2_budget")

    # 2b. Is the LLM only semantic similarity? The script ranking links by sentence-embedding similarity instead.
    md += ["## 2b. LLM ranking vs embedding ranking (no LLM)", "",
           "Same dive search; when no route is known, links are ranked by the LLM (guide), by sentence-embedding "
           "similarity to the target and the biggest landmarks (lmsim), to the target only (sim), or by size (hub).", ""]
    rows = []
    for b in (1, 6):
        for sp in ("medium", "hard", "extreme"):
            g, lm = guide(budget=b), "_".join(p for p in ["landmark_lmsim_dive", f"q{b}" if b != 6 else "", "random50_s0"] if p)
            sim = "_".join(p for p in ["landmark_sim_dive", f"q{b}" if b != 6 else "", "random50_s0"] if p)
            if not keys(lm, sp):
                continue
            rows.append([str(b), sp, pct(g, sp), pct(lm, sp), pct(sim, sp) if (RESULTS / sim).exists() else "-",
                         pct(script(budget=b), sp), paired(g, lm, sp)])
    md += [table(["lookups/move", "split", "guide (LLM)", "embedding: lmsim", "embedding: sim", "hub (script)",
                  "guide-only vs lmsim-only wins"], rows), ""]

    # 3. Final agent: main results and validation.
    md += ["## 3. Final agent (guide, gpt-6-luna, 6 lookups/move)", ""]
    rows = []
    for label, name in (("guide", guide()), ("guide, seed 1", guide(seed=1)), ("guide, all links", guide(rule="alllinks")),
                        ("guide, closest rule", "_".join(["guide", LUNA, "rlow", "dive", "s0"])),
                        ("guide + no_revisit", guide_norev()),
                        ("guide qwen4-35b-a3b", guide("qwen-qwen4-35b-a3b")),
                        ("script (no LLM)", script()), ("script, seed 1", script(seed=1)),
                        ("script, all links", script(rule="alllinks")), ("script, closest rule", "landmark_dive_s0"),
                        ("bare gpt-6-luna", f"bare_{LUNA}_rlow_random50_s0")):
        rows.append([label] + [pct(name, sp) for sp in ("easy", "medium", "hard")] + [usage(name, "hard")])
    md += [table(["agent", "easy", "medium", "hard", "LLM usage (hard)"], rows), ""]
    rows = []
    for label, a, b in (("guide vs script", guide(), script()), ("guide vs script, seed 1", guide(seed=1), script(seed=1)),
                        ("guide vs script, all links", guide(rule="alllinks"), script(rule="alllinks")),
                        ("guide vs script, closest rule", "_".join(["guide", LUNA, "rlow", "dive", "s0"]), "landmark_dive_s0"),
                        ("guide + no_revisit vs guide", guide_norev(), guide()),
                        ("guide vs bare", guide(), f"bare_{LUNA}_rlow_random50_s0")):
        rows.append([label] + [paired(a, b, sp) for sp in ("medium", "hard")])
    md += [table(["comparison", "medium", "hard"], rows), ""]

    # 4. Models: bare vs guide at 1 lookup/move on hard.
    md += ["## 4. Models (hard split)", ""]
    rows, dots = [], []
    shared = set.intersection(*(set(keys(f"bare_{mid}_rlow_random50_s0", "hard")) | set() for mid, _ in MODELS))
    shared &= set.intersection(*(set(keys(guide(mid, budget=1), "hard")) for mid, _ in MODELS))
    shared = sorted(shared)  # the dev30 games: every model played them bare and with the guide
    for mid, label in MODELS:
        b, g = f"bare_{mid}_rlow_random50_s0", guide(mid, budget=1)
        common = shared
        vb, vg = rate(b, "hard", common)[0], rate(g, "hard", common)[0]
        rows.append([label, pct(b, "hard"), pct(g, "hard"), f"{len(common)}",
                     f"{vb:.0f}% / {vg:.0f}%" if vb is not None and vg is not None else "-",
                     paired(g, script(budget=1), "hard"), usage(g, "hard")])
        dots.append((label, vb, vg))
    md += [table(["model", "bare", "guide, 1 lookup/move", "common games", "bare / guide on common games",
                  "guide vs script (1 lookup/move)", "guide usage"], rows), "",
           f"Script with 1 lookup/move: {pct(script(budget=1), 'hard')}; on the common games "
           f"{pct(script(budget=1), 'hard', shared)}. The figure uses the common games. DeepSeek and Qwen guide runs use "
           "max_tokens 16384 (at 4096 their reasoning used up the limit and returned empty answers).", ""]
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    dots = [d for d in dots if d[1] is not None and d[2] is not None]
    for y, (label, vb, vg) in enumerate(dots):
        ax.plot([vb, vg], [y, y], color=GRID, linewidth=2, zorder=1)
        ax.scatter([vb], [y], color=BARE, s=36, zorder=2, label="bare LLM")
        ax.scatter([vg], [y], color=GUIDE, s=36, zorder=2, label="guide (code search + LLM), 1 lookup/move")
        ax.text(vg + 2, y, f"{vg:.0f}", va="center", fontsize=7, color=INK)
        ax.text(vb - 2, y, f"{vb:.0f}", va="center", ha="right", fontsize=7, color=INK)
    sv = rate(script(budget=1), "hard", shared)[0]
    if sv is not None:
        ax.axvline(sv, color=SCRIPT, linewidth=1.5, linestyle="--", label=f"script, no LLM ({sv:.0f}%)")
    ax.set_yticks(range(len(dots)), [d[0] for d in dots], color=INK, fontsize=8)
    ax.set_xlim(-8, 105)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(f"Hard games solved (%), the same {len(shared)} games for every model", color=INK2, fontsize=8)
    legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "fig3_models")

    # 5. Longer games: our extreme splits (9-10 clicks).
    md += ["## 5. Longer games: extreme splits (9-10 clicks, 100 games each)", "",
           "`extreme` was made after the agent design was frozen; `no_revisit` was then added after reading the "
           "extreme logs, so its extreme number is post hoc and `extreme2` (made afterwards) is its clean test.", ""]
    agents = [("bare gpt-6-luna", f"bare_{LUNA}_rlow_random50_s0", BARE),
              ("script, 6 lookups", script(), SCRIPT), ("script, 24 lookups", script(24), SCRIPT),
              ("guide, 6 lookups", guide(), GUIDE), ("guide + no_revisit, 6 lookups", guide_norev(), GUIDE),
              ("guide, 24 lookups", guide(budget=24), GUIDE)]
    others = [("guide gpt-6-sol, 6 lookups", guide("openai-gpt-6-sol")),
              ("guide qwen4-35b-a3b, 6 lookups", guide("qwen-qwen4-35b-a3b")),
              ("guide + no_revisit, 24 lookups", guide_norev(24))]
    splits = [s for s in ("extreme", "extreme2") if any(keys(n, s) for _, n, _ in agents)]
    rows = []
    for label, name in [(a, n) for a, n, _ in agents] + others:
        seed1 = name.replace("_s0", "_s1")
        rows.append([label] + [pct(name, s) for s in splits] + [pct(seed1, "extreme") if (RESULTS / seed1).exists()
                                                                else "-"])
    md += [table(["agent"] + splits + ["extreme, seed 1"], rows), ""]
    rows = []
    for label, a, b in (("guide vs script, 6 lookups", guide(), script()),
                        ("guide vs script, 24 lookups", guide(budget=24), script(24)),
                        ("guide + no_revisit vs script, 6 lookups", guide_norev(), script()),
                        ("guide + no_revisit vs guide, 6 lookups", guide_norev(), guide()),
                        ("guide vs bare", guide(), f"bare_{LUNA}_rlow_random50_s0")):
        rows.append([label] + [paired(a, b, s) for s in splits])
    rows.append(["guide vs script, 6 lookups, seed 1", paired(guide(seed=1), script(seed=1), "extreme")]
                + ["-"] * (len(splits) - 1))
    rows.append(["guide vs script, 24 lookups, seed 1", paired(guide(budget=24, seed=1), script(24, seed=1), "extreme")]
                + ["-"] * (len(splits) - 1))
    md += [table(["comparison"] + splits, rows), ""]
    fig, axes = plt.subplots(1, len(splits), figsize=(6.5, 2.8), sharey=True, squeeze=False)
    for ax, sp in zip(axes[0], splits):
        for y, (label, name, color) in enumerate(agents):  # one row per agent in every panel: the y axis is shared
            v = rate(name, sp)[0]
            if v is None:
                ax.text(1.5, y, "not run", va="center", fontsize=7, color=INK2)
                continue
            ax.barh(y, v, 0.7, color=color)
            ax.text(v + 1.5, y, f"{v:.0f}", va="center", fontsize=7, color=INK)
        ax.set_xlim(0, 110)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Games solved (%)", color=INK2, fontsize=8)
        ax.set_title(sp, fontsize=9, color=INK, loc="left")
    axes[0][0].set_yticks(range(len(agents)), [a[0] for a in agents], color=INK, fontsize=8)
    axes[0][0].invert_yaxis()
    save(fig, "fig4_extreme")

    # 6. The standard game: backlinks from the LLM's memory instead of lookups.
    md += ["## 6. Standard game: backlinks recalled by the LLM, no lookups", ""]
    rows = []
    trio = [("bare gpt-6-luna", f"bare_{LUNA}_rlow_random50_s0", BARE),
            ("guide + recall (no lookups)", guide(extra="recall"), RECALL),
            ("guide (6 lookups/move)", guide(), GUIDE)]
    for label, name, _ in trio:
        rows.append([label] + [pct(name, sp) for sp in ("medium", "hard")] + [usage(name, "hard")])
    for mid, label in (("google-gemini-4-hydrogen", "gemini-4-hydrogen"), ("openai-gpt-6-sol", "gpt-6-sol")):
        name, b = guide(mid, extra="recall"), f"bare_{mid}_rlow_random50_s0"
        ks = {sp: keys(name, sp) for sp in ("medium", "hard")}
        rows.append([f"guide + recall, {label}"] + [pct(name, sp) for sp in ("medium", "hard")] + [usage(name, "hard")])
        rows.append([f"bare {label}, same games"] + [pct(b, sp, ks[sp]) for sp in ("medium", "hard")] + ["-"])
    md += [table(["agent", "medium", "hard", "LLM usage (hard)"], rows), "",
           table(["comparison", "medium", "hard"],
                 [["guide + recall vs bare, gpt-6-luna"] + [paired(guide(extra="recall"), f"bare_{LUNA}_rlow_random50_s0",
                                                                  sp) for sp in ("medium", "hard")]]), ""]
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    bars(ax, ["medium", "hard"], [(label, color, [rate(name, sp)[0] for sp in ("medium", "hard")])
                                  for label, name, color in trio])
    style(ax)
    ax.set_title("gpt-6-luna: recalled backlinks vs looked-up backlinks", fontsize=9, color=INK, loc="left")
    legend(ax, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig5_recall")

    # 7. What models know about backlinks (scripts/probe_recall.py).
    import json
    md += ["## 7. Backlink knowledge probe (30 targets per split)", "",
           "Share of targets for which the model named at least one page that really links to the target.", ""]
    rows, probe = [], {}
    for mid, label in MODELS:
        f = RESULTS / "recall_probe" / f"{mid}.json"
        if not f.exists():
            missing.add(str(f.relative_to(RESULTS)))
            continue
        recs = json.loads(f.read_text())
        probe[label] = []
        for sp in ("easy", "medium", "hard"):
            rs = [r for r in recs if r["split"] == sp]
            probe[label].append(100 * sum(r["true"] > 0 for r in rs) / len(rs) if rs else None)
        rows.append([label] + [f"{v:.0f}%" if v is not None else "-" for v in probe[label]])
    md += [table(["model", "easy", "medium", "hard"], rows), ""]
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    names = list(probe)
    def wrap(n):  # break a model id at the hyphen nearest its middle
        cuts = [i for i, c in enumerate(n) if c == "-"]
        i = min(cuts, key=lambda i: abs(i - len(n) / 2)) if cuts else None
        return n if i is None else n[: i + 1] + "\n" + n[i + 1:]
    bars(ax, [wrap(n) for n in names],
         [(sp, c, [probe[n][i] for n in names]) for i, (sp, c) in enumerate(zip(("easy", "medium", "hard"), RAMP))])
    style(ax, "Targets with a true backlink named (%)")
    ax.tick_params(axis="x", labelsize=7)
    legend(ax, loc="upper left", ncol=3)
    save(fig, "fig6_probe")

    # 8. Ideas that did not help (hard split, gpt-6-luna guide).
    md += ["## 8. Switches that did not help (guide, gpt-6-luna, hard)", ""]
    rows = []
    for label, a, b in (("aim (LLM picks lookups), 1 lookup", guide(extra="", budget=1).replace("dive", "dive_aim"),
                         guide(budget=1)),
                        ("aim, 2 lookups", guide(budget=2).replace("dive", "dive_aim"), guide(budget=2)),
                        ("bridges (LLM proposes pages), 0 lookups", guide(budget=0).replace("dive", "dive_b20"),
                         guide(budget=0)),
                        ("bridges, 1 lookup", guide(budget=1).replace("dive", "dive_b20"), guide(budget=1)),
                        ("bridges, 6 lookups", guide().replace("dive", "dive_b20"), guide()),
                        ("previews (3/move), 0 lookups", guide(budget=0).replace("dive", "dive_p3"), guide(budget=0)),
                        ("previews (3/move), 1 lookup", guide(budget=1).replace("dive", "dive_p3"), guide(budget=1))):
        rows.append([label, pct(a, "hard"), pct(b, "hard"), paired(a, b, "hard")])
    md += [table(["switch", "with", "without", "with-only vs without-only wins"], rows), ""]

    md += ["## Figures", ""] + [f"- `{p.name}`" for p in sorted(OUT.glob("*.png"))] + [""]
    if missing:
        md += ["## Runs not found (skipped)", ""] + [f"- {m}" for m in sorted(missing)] + [""]
    (OUT / "facts.md").write_text("\n".join(md))
    print(f"wrote {OUT / 'facts.md'} and {len(list(OUT.glob('*.png')))} figures; {len(missing)} runs not found")


if __name__ == "__main__":
    main()
