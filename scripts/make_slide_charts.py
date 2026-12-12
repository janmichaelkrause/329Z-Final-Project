"""Charts for the demo slides, in the style of results/report_figures/fig6_probe.png.

  python scripts/make_slide_charts.py     # writes results/report_figures/slide_*.png

The numbers are the ones in results/report_figures/facts.md (random 50 links, gpt-6-luna unless a model is named,
one lookup per move unless stated): section 2 (lookups), 2b and 3 (medium/hard), 4 (models).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "report_figures"
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
AGENT, SCRIPT, BARE, MEMORY, OTHER = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#8a8a8a"


def axes(w: float, h: float, ylabel: str):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel(ylabel, fontsize=13, color=SUB)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SUB)
    ax.tick_params(colors=SUB, labelsize=12.5)
    return fig, ax


def bars(ax, xs, values, width, color, label):
    ax.bar(xs, values, width=width, color=color, label=label, zorder=2)
    for x, v in zip(xs, values):
        ax.text(x, v + 1.5, f"{v}", ha="center", va="bottom", fontsize=12.5, color=INK)


def legend(ax, ncol):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=ncol, frameon=False, fontsize=12.5,
              labelcolor=INK, handlelength=1.4, columnspacing=1.8)


def results():
    """Our agent, the script and the bare LLM on medium (150 games) and hard (100 games)."""
    fig, ax = axes(5.6, 4.3, "Games solved (%)")
    w = 0.26
    for k, (name, color, vals) in enumerate((("GPT-6 Luna alone", BARE, [33, 3]), ("script, no LLM", SCRIPT, [71, 62]),
                                             ("our agent", AGENT, [95, 85]))):
        bars(ax, [i + (k - 1) * (w + 0.02) for i in range(2)], vals, w, color, name)
    ax.set_xticks(range(2), ["medium\n(5–6 clicks)", "hard\n(7–8 clicks)"])
    legend(ax, 1)
    fig.savefig(OUT / "slide_results.png", facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def models():
    """Seven models on hard games: alone (30 games each, Luna 100) and inside our agent (100 games)."""
    names = ["Qwen4\n35B-A3B", "Claude\nHaiku 5.5", "DeepSeek\nV4.1 Flash", "GPT-6\nLuna", "Claude\nSonnet 5.5",
             "Gemini 4\nHydrogen", "GPT-6\nSol"]
    alone, agent = [0, 0, 3, 3, 7, 7, 7], [86, 84, 81, 85, 86, 86, 89]
    fig, ax = axes(9.2, 4.3, "Hard games solved (%)")
    w = 0.36
    bars(ax, [i - w / 2 - 0.01 for i in range(7)], alone, w, BARE, "the model alone")
    bars(ax, [i + w / 2 + 0.01 for i in range(7)], agent, w, AGENT, "the model in our agent")
    ax.axhline(62, color=SCRIPT, lw=2.2, ls=(0, (5, 3)), zorder=3, label="script, no LLM (62%)")
    ax.set_xticks(range(7), names)
    ax.set_xlim(-0.6, 6.6)
    legend(ax, 3)
    fig.savefig(OUT / "slide_models.png", facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def lookups():
    """Hard games solved against lookups per move: the script catches up with the agent."""
    budgets = [0, 1, 2, 3, 6, 12, 24]
    agent, script = [14, 85, 90, 92, 98, 99, 100], [0, 62, 74, 82, 94, 97, 100]
    fig, ax = axes(7.2, 4.3, "Hard games solved (%)")
    xs = range(len(budgets))
    ax.plot(xs, agent, color=AGENT, lw=2.6, marker="o", ms=7, label="our agent", zorder=3)
    ax.plot(xs, script, color=SCRIPT, lw=2.6, marker="o", ms=7, label="script, no LLM", zorder=3)
    for i in (1, 4):  # the two settings named on the slide
        ax.text(i, agent[i] + 3.5, f"{agent[i]}", ha="center", fontsize=12.5, color=INK)
        ax.text(i + 0.12, script[i] - 8.5, f"{script[i]}", ha="left", fontsize=12.5, color=INK)
    ax.set_xticks(xs, [str(b) for b in budgets])
    ax.set_xlabel("“What links here?” lookups per move", fontsize=13, color=SUB)
    ax.legend(loc="lower right", frameon=False, fontsize=12.5, labelcolor=INK)
    fig.savefig(OUT / "slide_lookups.png", facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def ladder():
    """Who runs the search, on hard games: the four numbers of the approach slide."""
    fig, ax = axes(7.4, 4.3, "Hard games solved (%)")
    names = ["LLM alone,\nno search", "LLM runs\nthe search", "script runs\nthe search,\nno LLM",
             "code searches,\nLLM points"]
    for i, (v, color) in enumerate(zip([3, 36, 62, 85], [BARE, OTHER, SCRIPT, AGENT])):
        bars(ax, [i], [v], 0.62, color, None)
    ax.set_xticks(range(4), names)
    fig.savefig(OUT / "slide_ladder.png", facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def wander():
    """The bare LLM on Safiabad -> Kajgana: true clicks to the target after every move."""
    log = OUT.parent / "bare_openai-gpt-6-luna_rlow_random50_s0" / "extreme" / "game_000.jsonl"
    steps = [r for r in map(json.loads, log.read_text().splitlines()) if r["type"] == "step"]
    dist = [steps[0]["dist_before"]] + [s["dist_after"] for s in steps]
    fig, ax = plt.subplots(figsize=(8.6, 4.3), dpi=200)
    ax.plot(range(len(dist)), dist, color=BARE, lw=2.6, marker="o", ms=6, zorder=3)
    ax.set_ylim(0, 10)
    ax.set_xlim(-0.5, 30.5)
    ax.set_xlabel("Move", fontsize=13, color=SUB)
    ax.set_ylabel("Clicks still needed to reach the target", fontsize=13, color=SUB)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SUB)
    ax.tick_params(colors=SUB, labelsize=12.5)
    best = next(i + 1 for i, s in enumerate(steps) if s["to"] == "Croatia")
    ax.annotate("reaches Croatia,\n3 clicks away", (best, dist[best]), (best - 7.5, 1.0), fontsize=12.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=SUB, lw=1.2))
    ax.annotate(f"out of moves on\n“{steps[-1]['to']}”", (30, dist[30]), (24.2, 7.6), fontsize=12.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=SUB, lw=1.2))
    ax.text(0.4, 9.35, "start: Safiabad", fontsize=12.5, color=INK)
    fig.savefig(OUT / "slide_wander.png", facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def step3():
    """Who picks the link when no route is known (hard games, one lookup per move)."""
    fig, ax = axes(6.4, 4.3, "Hard games solved (%)")
    names = ["the biggest page\n(the script)", "the most similar link\n(embeddings)", "the LLM\n(our agent)"]
    for i, (v, color) in enumerate(zip([62, 62, 85], [SCRIPT, OTHER, AGENT])):
        bars(ax, [i], [v], 0.6, color, None)
    ax.set_xticks(range(3), names)
    fig.savefig(OUT / "slide_step3.png", facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def memory():
    """The standard game: the same agent with the LLM's memory in place of the lookups."""
    fig, ax = axes(6.6, 4.3, "Games solved (%)")
    w = 0.26
    for k, (name, color, vals) in enumerate((("GPT-6 Luna alone", BARE, [33, 3]),
                                             ("our agent from memory, no lookups", MEMORY, [45, 5]),
                                             ("our agent, one lookup per move", AGENT, [95, 85]))):
        bars(ax, [i + (k - 1) * (w + 0.02) for i in range(2)], vals, w, color, name)
    ax.set_xticks(range(2), ["medium\n(5–6 clicks)", "hard\n(7–8 clicks)"])
    legend(ax, 1)
    fig.savefig(OUT / "slide_memory.png", facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    for chart in (results, models, lookups, ladder, wander, step3, memory):
        chart()
    print("wrote the slide_*.png charts to", OUT)
