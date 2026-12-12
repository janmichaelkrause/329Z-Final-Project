"""Draw the two slide diagrams: the agent's loop, and one real game where the two sides meet.

  python scripts/make_diagrams.py     # writes results/report_figures/diagram_loop.png and diagram_race.png

The race is hard game 19 at one lookup per move (KTGR -> Basigonia), from the logs in
results/guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0 and results/landmark_dive_q1_random50_s0.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "report_figures"
INK, SUB = "#191919", "#666666"
CODE, CODE_FILL = "#257de0", "#e6f0fd"
LLM, LLM_FILL = "#6a4ce2", "#eeeafc"
plt.rcParams["font.family"] = ["Arial", "Helvetica", "DejaVu Sans"]  # Arial: its bold face is found


def canvas(w: float, h: float):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def arrow(ax, p, q, color=INK, lw=2.2, rad=0.0, ls="-", head=18):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=3))


def box(ax, x, y, w, h, title, lines, edge, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.14", fc=fill, ec=edge, lw=2.2))
    ax.text(x + 0.22, y + h - 0.24, title, fontsize=17, fontweight="bold", color=INK, va="top")
    ax.text(x + 0.22, y + h - 0.78, "\n".join(lines), fontsize=14.5, color=INK, va="top", linespacing=1.4)


def key(ax, x, y):
    for dx, color, fill, name in ((0, CODE, CODE_FILL, "code"), (1.25, LLM, LLM_FILL, "LLM")):
        ax.add_patch(Rectangle((x + dx, y), 0.3, 0.3, fc=fill, ec=color, lw=2))
        ax.text(x + dx + 0.42, y + 0.15, name, fontsize=14, color=INK, va="center")


def loop():
    fig, ax = canvas(12.4, 5.5)
    ax.text(0.3, 5.12, "Every move:", fontsize=15, color=SUB, va="center")
    key(ax, 9.75, 4.97)
    box(ax, 0.3, 2.45, 3.45, 1.95, "1  Code looks up one page",
        ["“What links here?” for a", "page found so far.", "Up to 50 more pages found."], CODE, CODE_FILL)
    box(ax, 4.55, 2.45, 3.15, 1.95, "2  Code checks",
        ["Does the current page", "link to a page found", "so far?"], CODE, CODE_FILL)
    box(ax, 8.6, 3.3, 3.5, 1.3, "Code follows the route",
        ["No LLM call."], CODE, CODE_FILL)
    box(ax, 8.6, 0.85, 3.5, 1.75, "3  The LLM picks a link",
        ["It sees the target, the main", "pages found and the 50 links."], LLM, LLM_FILL)
    arrow(ax, (3.75, 3.4), (4.55, 3.4))
    arrow(ax, (7.7, 3.75), (8.6, 3.95))
    ax.text(8.1, 4.12, "yes", fontsize=14, color=INK, ha="center")
    arrow(ax, (7.7, 3.0), (8.6, 2.05))
    ax.text(7.95, 2.3, "no", fontsize=14, color=INK, ha="center")
    ax.plot([8.6, 2.02, 2.02], [1.2, 1.2, 2.3], color=INK, lw=2.2, solid_capstyle="round", zorder=3)  # back to step 1
    arrow(ax, (2.02, 2.2), (2.02, 2.45))
    ax.text(5.3, 1.36, "next move", fontsize=14, color=INK, ha="center")
    ax.text(0.3, 0.32, "The script (our no-LLM baseline) is the same loop, but in step 3 it clicks the biggest page.",
            fontsize=14, color=SUB, va="center")
    fig.savefig(OUT / "diagram_loop.png", facecolor="white")
    plt.close(fig)


def race():
    names = ["KTGR", "Missouri", "Philippines", "Pine", "Lepidoptera", "Tortricidae", "Olethreutinae", "Olethreutini",
             "Basigonia"]
    fig, ax = canvas(13.2, 5.3)
    y, xs = 2.75, [0.95 + i * 1.415 for i in range(len(names))]
    for i in range(len(names) - 1):  # the clicks, left to right
        color = LLM if i < 3 else INK if i == 3 else CODE
        arrow(ax, (xs[i] + 0.16, y), (xs[i + 1] - 0.16, y), color=color, lw=3.4 if i == 3 else 2.6)
    for i in range(len(names) - 1, 4, -1):  # the lookups, right to left, above the line
        arrow(ax, (xs[i] - 0.1, y + 0.2), (xs[i - 1] + 0.1, y + 0.2), color=CODE, lw=1.8, rad=0.55, ls=(0, (4, 3)), head=13)
    for i, (x, name) in enumerate(zip(xs, names)):
        end = i in (0, len(names) - 1)
        edge = INK if end else LLM if i < 4 else CODE
        ax.add_patch(Circle((x, y), 0.15, fc=INK if end else "white", ec=edge, lw=2.4, zorder=4))
        drop = 0.5 if i % 2 == 0 else 1.0
        if drop > 0.5:
            ax.plot([x, x], [y - 0.2, y - drop + 0.2], color="#c9c9c9", lw=1.2, zorder=1)
        ax.text(x, y - drop, name, fontsize=14.5, color=INK, ha="center", va="center", fontweight="bold" if end else None)
    ax.text(xs[0], y - 0.88, "start", fontsize=13, color=SUB, ha="center", va="center")
    ax.text(xs[-1], y - 0.88, "target", fontsize=13, color=SUB, ha="center", va="center")

    mid = (xs[0] + xs[3]) / 2
    ax.plot([xs[0], xs[3]], [y + 0.55, y + 0.55], color=LLM, lw=2.2)
    ax.text(mid, y + 0.83, "The LLM picks the link (3 calls)", fontsize=14.5, color=INK, ha="center")
    mid = (xs[4] + xs[8]) / 2
    ax.text(mid, y + 1.33, "Code searches backward from the target (5 lookups)", fontsize=14.5, color=INK, ha="center")
    ax.text(mid, y - 1.62, "Then code follows the route. No LLM.", fontsize=14.5, color=INK, ha="center")
    ax.plot([xs[4], xs[8]], [y - 1.36, y - 1.36], color=CODE, lw=2.2)
    meet = (xs[3] + xs[4]) / 2
    ax.text(meet, y + 2.08, "The two sides meet:\nPine links to Lepidoptera", fontsize=14.5, color=INK, ha="center",
            fontweight="bold", linespacing=1.3)
    arrow(ax, (meet, y + 1.72), (meet, y + 0.16), color=INK, lw=1.6, head=13)
    ax.text(0.35, 0.33, "The script, with no LLM, on the same race: KTGR → KGMY → WPGB → WAMZ → KTOM-FM → …   "
            "28 radio stations, never closer than 6 clicks.", fontsize=13.5, color=SUB, va="center")
    fig.savefig(OUT / "diagram_race.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    loop()
    race()
    print("wrote", OUT / "diagram_loop.png", "and", OUT / "diagram_race.png")
