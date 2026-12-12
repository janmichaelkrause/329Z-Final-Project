"""Where do landmark agents win and lose? Graph-only replay of logged games, no LLM calls.

For tool-agent runs with landmarks, frontier or autoexpand, it replays every game through the agent's own
landmark code (the logged what_links_here calls, and the automatic expansions for autoexpand), so the
landmark set at each move is exact. For the no-LLM script (--agent landmark) it reads the logged mode.

Per run, split into won and lost games:
  contact     share of games that ever stood on a page linking to a landmark (from there the route is known)
  first       median move of first contact, among games with contact
  landmarks   median number of landmarks known at the end of the game
  followed    when a landmark was linked, how often the agent clicked the closest one
  wlh/game    what_links_here calls per game, and the share that repeated a page already asked about

  python scripts/analyze_landmarks.py results/tool_..._all+landmarks+notes_random50_s0 results/landmark_random50_s0
"""

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wikiagent.agents.tool_agent import LANDMARK_TOOLS, ToolAgent  # noqa: E402
from wikiagent.data import load_graph, load_split  # noqa: E402
from wikiagent.env import WikiRaceGame  # noqa: E402


def replay_tool_game(graph, t2i, cfg, recs):
    head = recs[0]
    start, target = load_split(head["split"])[head["game_id"]]
    game = WikiRaceGame(graph, start, target, max_steps=cfg.get("max_steps", 30), max_choices=cfg.get("max_choices", 50),
                        seed=cfg.get("seed", 0), choice_rule=cfg.get("choice_rule", "closest"))
    tools = tuple(t for t in cfg["tools"] if t in LANDMARK_TOOLS + ("find",))
    agent = ToolAgent(llm=None, embedder=None, tools=tools, auto_expansions=cfg.get("auto_expansions", 6),
                      search=cfg.get("search", "bfs"))
    agent.reset(game)
    auto = "autoexpand" in tools
    out = {"contact": None, "followed": 0, "linked_moves": 0, "wlh": 0, "repeats": 0}
    asked: set[int] = set()
    for s in (r for r in recs if r["type"] == "step"):
        if auto:
            agent._auto_expand(game)
        lm = agent.landmarks(game)
        for tc in s["agent"].get("tool_calls", []):
            if tc["name"] != "what_links_here" or tc.get("error"):
                continue
            page = game.find_page(str(tc["args"].get("page") or game.target_title))
            out["wlh"] += 1
            out["repeats"] += page in asked or page == target
            asked.add(page)
            agent._run_info_tool(game, "what_links_here", tc["args"])
        linked = [lm[c.page_id][0] for c in game.all_links() if c.page_id in lm]
        if linked:
            out["contact"] = out["contact"] or s["step"]
            out["linked_moves"] += 1
            dst = t2i[s["to"]]
            out["followed"] += s["kind"] == "click" and dst in lm and lm[dst][0] == min(linked)
        game._move(s["kind"], t2i[s["to"]])
    out["landmarks"] = len(agent.landmarks(game)) - 1
    return out


def script_game(recs):
    steps = [r for r in recs if r["type"] == "step"]
    contact = next((s["step"] for s in steps if s["agent"]["mode"] == "landmark"), None)
    n = sum(s["agent"]["mode"] == "landmark" for s in steps)
    return {"contact": contact, "followed": n, "linked_moves": n, "wlh": None, "repeats": 0,
            "landmarks": steps[-1]["agent"]["landmarks"] if steps else 0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--splits", default="medium,hard")
    args = p.parse_args()
    graph = load_graph()
    t2i = {t: int(i) for i, t in graph.id_to_title.items() if t}

    print("| run | split | games | outcome | contact | first contact (median move) | landmarks at end (median) "
          "| followed closest landmark | what_links_here per game (repeats) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for run in map(Path, args.runs):
        cfg = json.loads((run / "config.json").read_text())
        for split in args.splits.split(","):
            rows = []
            for log in sorted((run / split).glob("game_*.jsonl")):
                recs = [json.loads(line) for line in log.read_text().splitlines()]
                if recs[-1]["type"] != "result":
                    continue
                info = script_game(recs) if cfg["agent"] == "landmark" else replay_tool_game(graph, t2i, cfg, recs)
                rows.append((recs[-1]["status"] == "completed", info))
            for label, keep in (("won", True), ("lost", False)):
                rs = [i for ok, i in rows if ok == keep]
                if not rs:
                    continue
                firsts = [i["contact"] for i in rs if i["contact"]]
                linked = sum(i["linked_moves"] for i in rs)
                wlh = sum(i["wlh"] or 0 for i in rs)
                followed = f"{100 * sum(i['followed'] for i in rs) / linked:.0f}% of {linked} moves" if linked else "-"
                calls = f"{wlh / len(rs):.1f} ({100 * sum(i['repeats'] for i in rs) / wlh:.0f}%)" if wlh else "-"
                print(f"| {run.name} | {split} | {len(rows)} | {label} {len(rs)} | {100 * len(firsts) / len(rs):.0f}% "
                      f"| {st.median(firsts) if firsts else '-'} | {st.median(i['landmarks'] for i in rs):.0f} "
                      f"| {followed} | {calls} |")


if __name__ == "__main__":
    main()
