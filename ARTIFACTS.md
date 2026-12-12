# Artifacts

CS 329Z final project, Jan Michael Krause: an agent for WikiRace in which code searches and the
LLM points.

Repository: https://github.com/janmichaelkrause/329Z-Final-Project

The report is submitted separately. Everything below is in this repository; links are relative to
its root.

## Start here

- [README.md](README.md): what the project is, the main results, install, quick start, API keys,
  and the commands that reproduce every result.

## Results

- [results/report_figures/facts.md](results/report_figures/facts.md): every number in the report
  and the slides, with the number of races and a paired significance test, generated from the logs
  by [scripts/make_figures.py](scripts/make_figures.py).
- [results/README.md](results/README.md): index of the run logs. It maps each result in the report
  to the folder it comes from, explains how folders are named, and lists every run.
- [results/report_figures/paper/](results/report_figures/paper/): the report's figures (PDF), from
  [scripts/make_paper_figures.py](scripts/make_paper_figures.py).
- [results/report_figures/](results/report_figures/): the slide charts (`slide_*.png`) and the
  earlier summary figures (`fig1`–`fig6`).

## Run logs

[results/](results/) holds one folder per run and one file per race, with every move, the model's
answer, the true distances and the cost. The runs of the main results table (GPT-6 Luna, 50 random
links per page, one lookup per move, 150 medium and 100 hard races):

- LLM alone: [results/bare_openai-gpt-6-luna_rlow_random50_s0/](results/bare_openai-gpt-6-luna_rlow_random50_s0/)
- LLM with scaffolding tools: [results/tool_openai-gpt-6-luna_rlow_all_random50_s0/](results/tool_openai-gpt-6-luna_rlow_all_random50_s0/)
- LLM runs the search as a tool: [results/tool_openai-gpt-6-luna_rlow_all+landmarks+notes_random50_s0/](results/tool_openai-gpt-6-luna_rlow_all+landmarks+notes_random50_s0/)
- Script, no LLM: [results/landmark_dive_q1_random50_s0/](results/landmark_dive_q1_random50_s0/)
- Script with embedding similarity: [results/landmark_lmsim_dive_q1_random50_s0/](results/landmark_lmsim_dive_q1_random50_s0/)
- Our agent: [results/guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0/](results/guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0/)

## Demo

The race shown in the demo, KTGR → Basigonia (hard race 19), as played by:

- our agent: [game_019.jsonl](results/guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0/hard/game_019.jsonl)
- the script: [game_019.jsonl](results/landmark_dive_q1_random50_s0/hard/game_019.jsonl)
- the LLM alone: [game_019.jsonl](results/bare_openai-gpt-6-luna_rlow_random50_s0/hard/game_019.jsonl)

Replay one move by move with
`python scripts/replay.py results/guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0/hard/game_019.jsonl --compact --pace 1`
([scripts/replay.py](scripts/replay.py)). No API key needed.

## Code

- [wikiagent/agents/guide.py](wikiagent/agents/guide.py): our agent.
- [wikiagent/agents/baselines.py](wikiagent/agents/baselines.py): the baselines, including the
  no-LLM script (`LandmarkSearchAgent`) and the LLM alone (`BareLLMAgent`).
- [wikiagent/agents/tool_agent.py](wikiagent/agents/tool_agent.py): the LLM with tools.
- [wikiagent/env.py](wikiagent/env.py): the game on the benchmark's graph, with the display rules
  and the "What links here?" lookup.
- [wikiagent/recall.py](wikiagent/recall.py): linking pages recalled by the LLM, for the standard
  game.
- [wikiagent/metrics.py](wikiagent/metrics.py): success rate, failure types and the paired test.
- [scripts/run_eval.py](scripts/run_eval.py): runs an agent on many races and writes the logs.
- [tests/](tests/): offline tests on a small graph.

## Data

- [data/splits/extreme.csv](data/splits/extreme.csv) and [data/splits/extreme2.csv](data/splits/extreme2.csv):
  our two sets of 100 longer races (9–10 clicks), made by [scripts/make_split.py](scripts/make_split.py).
  The other races and the Wikipedia graph come from the LLM-WikiRace benchmark and are downloaded
  by [scripts/setup.sh](scripts/setup.sh).
- [data/subsets/dev30.json](data/subsets/dev30.json): the fixed 30-race subset used in early runs.
