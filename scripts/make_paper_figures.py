"""Figures for the final report, drawn at print size (ICLR text width is 5.5 in) so the fonts are not scaled.

  python scripts/make_paper_figures.py     # writes results/report_figures/paper/*.pdf

The numbers are the ones in results/report_figures/facts.md: random 50 links, gpt-6-luna unless a model is named,
one lookup per move unless stated.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "report_figures" / "paper"
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
AGENT, SCRIPT, BARE, MEMORY, OTHER = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#8a8a8a"
FS = 8  # points, as printed
HALF, FULL = 2.7, 5.5  # inches


def axes(w: float, h: float, ylabel: str | None, percent_on: str = "y"):
    fig, ax = plt.subplots(figsize=(w, h), layout="constrained")  # saved at exactly this size
    lim = ax.set_ylim if percent_on == "y" else ax.set_xlim
    ticks = ax.set_yticks if percent_on == "y" else ax.set_xticks
    lim(0, 108)
    ticks(range(0, 101, 20))
    if ylabel:
        (ax.set_ylabel if percent_on == "y" else ax.set_xlabel)(ylabel, fontsize=FS, color=SUB)
    ax.grid(axis=percent_on, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SUB)
        ax.spines[side].set_linewidth(0.7)
    ax.tick_params(colors=SUB, labelsize=FS, width=0.7, length=3)
    return fig, ax


def bars(ax, xs, values, width, color, label=None):
    ax.bar(xs, values, width=width, color=color, label=label, zorder=2)
    for x, v in zip(xs, values):
        ax.text(x, v + 1.5, f"{v}", ha="center", va="bottom", fontsize=FS, color=INK)


def legend(ax, ncol=1, **kw):
    ax.legend(**{"loc": "lower center", "bbox_to_anchor": (0.5, 1.0), "ncol": ncol, "frameon": False,
                 "fontsize": FS - 0.5, "labelcolor": INK, "handlelength": 1.3, "columnspacing": 1.4,
                 "borderaxespad": 0.2, **kw})


def save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def grouped(ax, series, groups, w=0.27):
    k0 = (len(series) - 1) / 2
    for k, (name, color, vals) in enumerate(series):
        bars(ax, [i + (k - k0) * (w + 0.02) for i in range(len(groups))], vals, w, color, name)
    ax.set_xticks(range(len(groups)), groups)


def leak():
    """Bare gpt-6-luna under the benchmark's link rule and under 50 random links (easy: 30 games)."""
    fig, ax = axes(HALF, 2.1, "Races solved (%)")
    grouped(ax, (("benchmark rule: the 50 closest links", OTHER, [90, 59, 10]), ("50 random links", BARE, [77, 33, 3])),
            ["easy", "medium", "hard"], w=0.36)
    legend(ax)
    save(fig, "leak")


def ladder():
    """Who runs the backward search, on hard games."""
    fig, ax = axes(HALF, 2.1, "Hard races solved (%)")
    for i, (v, color) in enumerate(zip([3, 36, 62, 85], [BARE, OTHER, SCRIPT, AGENT])):
        bars(ax, [i], [v], 0.62, color)
    ax.set_xticks(range(4), ["LLM\nalone", "LLM-run\nsearch", "scripted\nsearch", "ours"])
    save(fig, "ladder")


def step3():
    """Who picks the link when no route is known, on hard games."""
    fig, ax = axes(HALF, 2.1, "Hard races solved (%)")
    for i, (v, color) in enumerate(zip([62, 62, 85], [SCRIPT, OTHER, AGENT])):
        bars(ax, [i], [v], 0.6, color)
    ax.set_xticks(range(3), ["biggest page\n(the script)", "embedding\nsimilarity", "the LLM\n(ours)"])
    save(fig, "step3")


def lookups():
    """Hard games solved against lookups per move."""
    budgets = [0, 1, 2, 3, 6, 12, 24]
    agent, script = [14, 85, 90, 92, 98, 99, 100], [0, 62, 74, 82, 94, 97, 100]
    fig, ax = axes(HALF, 2.1, "Hard races solved (%)")
    xs = range(len(budgets))
    ax.plot(xs, agent, color=AGENT, lw=1.6, marker="o", ms=4, label="ours", zorder=3)
    ax.plot(xs, script, color=SCRIPT, lw=1.6, marker="o", ms=4, label="script, no LLM", zorder=3)
    for i in (1, 4):
        ax.text(i - 0.1, agent[i] + 3, f"{agent[i]}", ha="right", fontsize=FS, color=INK)
        ax.text(i + 0.15, script[i] - 10, f"{script[i]}", ha="left", fontsize=FS, color=INK)
    ax.set_xticks(xs, [str(b) for b in budgets])
    ax.set_xlabel("Lookups per move", fontsize=FS, color=SUB)
    ax.legend(loc="lower right", frameon=False, fontsize=FS - 0.5, labelcolor=INK)
    save(fig, "lookups")


def models():
    """Seven models on hard games: alone (30 games each, gpt-6-luna 100) and in our agent (100 games)."""
    names = ["Qwen4\n35B-A3B", "Claude\nHaiku 5.5", "DeepSeek\nV4.1 Flash", "GPT-6\nLuna", "Claude\nSonnet 5.5",
             "Gemini 4\nHydrogen", "GPT-6\nSol"]
    fig, ax = axes(FULL, 1.9, "Hard races solved (%)")
    w = 0.36
    bars(ax, [i - w / 2 - 0.01 for i in range(7)], [0, 0, 3, 3, 7, 7, 7], w, BARE, "the model alone")
    bars(ax, [i + w / 2 + 0.01 for i in range(7)], [86, 84, 81, 85, 86, 86, 89], w, AGENT, "the model in our agent")
    ax.axhline(62, color=SCRIPT, lw=1.4, ls=(0, (5, 3)), zorder=3, label="script, no LLM (62%)")
    ax.set_xticks(range(7), names, fontsize=FS - 1)
    ax.set_xlim(-0.6, 6.6)
    legend(ax, 3)
    save(fig, "models")


def memory():
    """The standard game: the same agent with links recalled by the LLM in place of lookups."""
    fig, ax = axes(HALF, 2.1, "Races solved (%)")
    grouped(ax, (("LLM alone", BARE, [33, 3]), ("ours, links recalled from memory", MEMORY, [45, 5]),
                 ("ours, one lookup per move", AGENT, [95, 85])), ["medium", "hard"])
    legend(ax)
    save(fig, "memory")


def probe():
    """Share of hard targets for which the model names at least one page that really links to it (30 targets)."""
    names = ["Qwen4 35B-A3B", "Claude Haiku 5.5", "GPT-6 Luna", "GPT-6 Sol", "DeepSeek V4.1 Flash", "Claude Sonnet 5.5",
             "Gemini 4 Hydrogen"]
    vals = [3, 3, 17, 23, 27, 37, 37]
    fig, ax = axes(HALF, 2.1, "Hard targets (%)", percent_on="x")
    ax.barh(range(7), vals, height=0.62, color=MEMORY, zorder=2)
    for i, v in enumerate(vals):
        ax.text(v + 2, i, f"{v}", va="center", fontsize=FS, color=INK)
    ax.set_yticks(range(7), names, fontsize=FS - 0.5)
    ax.tick_params(axis="y", length=0)
    save(fig, "probe")


if __name__ == "__main__":
    for chart in (leak, ladder, step3, lookups, models, memory, probe):
        chart()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")), "to", OUT)
