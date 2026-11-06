# CS329Z Final Project: A Tool-Using Agent for WikiRace

Jan Michael Krause, Stanford CS329Z

Frontier LLMs solve short WikiRace games but fail on long ones, mostly by looping instead of
replanning ([LLM-WikiRace](https://arxiv.org/abs/2602.16902), Ziomek et al., 2026). This repo
builds an agent with explicit memory, backtracking, page reading, similarity ranking, and
lookahead, and compares it against bare prompting and an embedding-greedy baseline on the
LLM-WikiRace benchmark.

## Setup

Requires Python 3.10+. Setup downloads the benchmark's graph snapshot from Hugging Face.

```bash
git clone https://github.com/janmichaelkrause/329Z-Final-Project.git
cd 329Z-Final-Project
bash scripts/setup.sh        # clones the benchmark into external/, installs deps, downloads the graph
cp .env.example .env         # then paste your OPENROUTER_API_KEY
python scripts/check_llm.py  # one test call: checks the key and tool calling
python -m pytest -q tests    # offline tests on a toy graph, no keys needed
```

## Running

Quick check, no API key needed:

```bash
python scripts/play.py --agent greedy --split hard --game 5
```

Evaluate on the fixed 30-game subsets (`data/subsets/dev30.json`) of medium and hard:

```bash
python scripts/run_eval.py --agent greedy                                   # embedding-greedy baseline
python scripts/run_eval.py --agent bare --model openai/gpt-6-luna --workers 4     # bare benchmark prompt
python scripts/run_eval.py --agent tool --model openai/gpt-6-luna --workers 4     # full agent
python scripts/summarize.py                                                 # results table + results/summary.csv
```

Ablations: pick tool agent components with `--tools`:

```bash
python scripts/run_eval.py --agent tool --model openai/gpt-6-luna --tools none
python scripts/run_eval.py --agent tool --model openai/gpt-6-luna --tools memory
python scripts/run_eval.py --agent tool --model openai/gpt-6-luna --tools memory,backtrack,rank
```

Watch one game move by move, with the model's reasoning and tool calls (used for the demo):

```bash
python scripts/play.py --agent tool --model openai/gpt-6-luna --split hard --game 5 --show-tools
```

Useful flags: `--games` (`dev30`, `all`, `0-9`, `1,5,7`), `--splits easy,medium,hard`,
`--embedder sbert|openai|hash`, `--max-steps 30`, `--reasoning-effort low|medium|high|none`.

Models: `vendor/model` names (e.g. `openai/gpt-6-luna`, `openai/gpt-6-sol`, see
[openrouter.ai/models](https://openrouter.ai/models)) go through OpenRouter with `OPENROUTER_API_KEY`, and
OpenRouter's reported cost is logged per game. `claude-*` names go to Anthropic directly, others to OpenAI
(or `OPENAI_BASE_URL`). Override with `--provider openrouter|openai|anthropic`. Runs resume
automatically: rerunning the same command skips finished games and retries errored ones.

## Methods compared

| Method | What it does |
|---|---|
| `random` | Uniform random link. Sanity floor. |
| `greedy` | Clicks the link whose title is most similar to the target title (MiniLM embeddings), preferring unvisited pages (Ebrahimi et al., 2025). No LLM. |
| `bare` | The benchmark's exact prompt and answer parsing: one LLM call per move, no tools. |
| `tool` | LLM with tools. Info tools are free in moves; `click_link` and `backtrack` each cost one move. |

Tool agent components (`--tools`):

| Component | Effect |
|---|---|
| `memory` | Visit counts, `[visited]` markers on links, list of dead ends, loop warning |
| `backtrack` | `backtrack(page)`: jump to any earlier page on the path (one move) |
| `rank` | `rank_links(top_k)`: links ranked by embedding similarity to the target |
| `read` | `read_page(index?)`: opening text of the current or a linked article (live Wikipedia API) |
| `lookahead` | `lookahead(index)`: list a linked page's links without moving |

## Metrics

Computed by `scripts/summarize.py` from the trajectory logs:

- **Success rate**: reached the target within 30 moves (the benchmark's budget).
- **Path ratio**: moves used / shortest path length (median). Shown over each method's own wins and over
  the games every compared run solved, since own-wins medians favor methods that only solve easy games.
  `summarize.py --pairwise` compares every pair of runs on the games both solved.
- **Revisits** (clicks onto an already-visited page; backtracks don't count) and **backtracks** per game.
- **Progress**: share of moves that reduced the true distance to the target.
- **Tokens and cost** per game. OpenRouter runs log the real cost; for other providers fill in `configs/pricing.yaml`.
- **Failure type**, checked in this order:
  - `error`: the agent or API raised.
  - `loop`: some page was entered by a click 3+ times (backtracks don't count).
  - `dead_end`: not looping, but no new closest distance to the target in the last 10+ moves.
  - `step_limit`: still making progress when the moves ran out.

## Repo layout

```
wikiagent/
  env.py            game with backtracking, on top of the benchmark's graph
  data.py           graph, splits, fixed subsets
  tools.py          memory summary, similarity ranking, lookahead, page reading
  embeddings.py     sbert / openai / hash title embedders with disk cache
  llm.py            OpenRouter / OpenAI / Anthropic chat client with tool calling and cost
  agents/           random, greedy, bare, tool agents
  runner.py         runs games, writes results/<run>/<split>/game_<id>.jsonl
  metrics.py        aggregation and results table
scripts/            setup.sh, check_llm.py, run_eval.py, play.py, summarize.py
data/subsets/       fixed evaluation subsets
configs/            pricing.yaml
tests/              offline tests on a toy graph
```

Each trajectory file has a `game` header (start, target, shortest path), one `step` line per
move (pages, true distances, the model's text and tool calls, tokens), and a final `result` line.

## Notes on the environment

- **Candidate links leak distance information.** When a page has more than 50 links, the
  benchmark shows the 50 with the shortest true distance to the target, then shuffles them.
  We keep this rule so numbers are comparable with the paper, but it means the optimal next
  link is always on screen. A `--max-choices` sweep or a random-50 variant could test how
  much this matters.
- **The graph has titles and links only.** `read_page` fetches live Wikipedia text, which can
  differ slightly from the snapshot.
- **Backtracking is ours.** The benchmark engine has no backtrack action, so `wikiagent/env.py`
  reimplements the game on the benchmark's graph, with the same candidate selection rule.
- The benchmark's prompt already includes the visited path. Our `memory` component adds what it
  lacks: revisit counts, visited markers on links, dead ends, and an explicit loop warning.

## References

- Ziomek et al. LLM-WikiRace Benchmark: How far can LLMs plan over real-world knowledge graphs? 2026. [code](https://github.com/JuliuszZiomek/LLM-WikiRace-Benchmark)
- Ebrahimi et al. Textual understanding boost in the WikiRace. arXiv:2511.10585, 2025.
- West & Leskovec. Human wayfinding in information networks. WWW 2012.
