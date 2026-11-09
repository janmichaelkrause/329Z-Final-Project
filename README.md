# CS329Z Final Project: A Tool-Using Agent for WikiRace

Jan Michael Krause, Stanford CS329Z

**WikiRace** is a game: start on one Wikipedia article and reach a target article by clicking
links only. Today's AI models are good at short races but fail on long ones, mostly because they
go in circles ([LLM-WikiRace](https://arxiv.org/abs/2602.16902), Ziomek et al., 2026).

This repo contains:
- an **AI agent** that plays WikiRace with extra tools: memory of where it has been, going back,
  reading pages, ranking links, previewing pages, and planning a route,
- **baselines** to compare against: the same AI with no tools, and a simple non-AI strategy,
- a **human mode** so you can play the same games yourself,
- the **logs of every game** behind the results in our report.

You need macOS or Linux (on Windows, use [WSL](https://learn.microsoft.com/windows/wsl/install)).
Everything up to step 3 is free and takes about 10 minutes.

## Quick start

### Step 1: Install

Check your Python version first:

```bash
python3 --version
```

You need **3.10 or newer**. On a Mac the built-in version is 3.9, which is too old. Install a newer
one with `brew install python@3.12` (or from [python.org](https://www.python.org/downloads/)), and
type `python3.12` instead of `python3` in the `venv` line below.

Then copy and paste these lines one at a time:

```bash
git clone https://github.com/janmichaelkrause/329Z-Final-Project.git
cd 329Z-Final-Project
python3 -m venv .venv
source .venv/bin/activate
bash scripts/setup.sh
```

`setup.sh` takes 3–10 minutes. It downloads the benchmark, the Wikipedia link graph (~100 MB) and
the Python packages (~1.5 GB with PyTorch). It prints a lot, including warnings; that's normal.
**It worked if the last line starts with `Setup done.`**

Check that everything is installed:

```bash
python -m pytest -q tests
```

**It worked if you see `30 passed`.**

> **Every time you open a new terminal**, go back into the project and turn the environment on
> again before running anything:
> ```bash
> cd 329Z-Final-Project
> source .venv/bin/activate
> ```
> Your prompt then starts with `(.venv)`. Forgetting this is the most common cause of errors.

### Step 2: Look at our results (free)

The logs of all our games are included, so you can rebuild our results table right away:

```bash
python scripts/summarize.py
```

You'll see one row per method and difficulty level (easy, medium, hard), with the success rate,
cost, and why games failed. These are the numbers in our report.

### Step 3: Watch a game (free)

This runs the simple non-AI strategy on one hard game:

```bash
python scripts/play.py --agent greedy --split hard --game 5
```

The first run takes about a minute (it downloads a small model). It prints each move, like
`3 -> Lepidoptera (dist 5)`, where `dist` is how many clicks away the target still is. Spoiler:
this strategy runs out of moves; it solves no hard games. At the end it shows the shortest
possible path.

### Step 4: Add an API key (needed for the AI agents)

All AI runs go through [OpenRouter](https://openrouter.ai), so one key covers everything.

1. Make an account at [openrouter.ai](https://openrouter.ai) and **add a few dollars of credits**
   (Settings → Credits). Keys without credits fail. $5 is plenty for trying things out.
2. Create a key at [openrouter.ai/keys](https://openrouter.ai/keys). It starts with `sk-or-`.
3. Create your settings file and paste the key in:
   ```bash
   cp .env.example .env
   ```
   Open `.env` in any text editor. Paste the key right after `OPENROUTER_API_KEY=` on the first
   line, with no spaces or quotes, and save. (`.env` is never uploaded to GitHub.)
4. Test it (costs less than $0.001):
   ```bash
   python scripts/check_llm.py
   ```
   **It worked if the last line is `OK`.**

### Step 5: Watch the AI agent play, or play yourself

Watch the agent play one game, with its reasoning and tool calls (about 2 minutes, about $0.01):

```bash
python scripts/play.py --agent tool --model openai/gpt-6-luna --split hard --game 5 --show-tools
```

Play the same game yourself (free, no key needed):

```bash
python scripts/play.py --agent human --split hard --game 5
```

Replay any logged game move by move, with the agent's tool calls, at the original pace (free):

```bash
python scripts/replay.py results/tool_openai-gpt-6-luna_rlow_all_s0/medium/game_060.jsonl
```

In human mode, type a link's number and press Enter to click it. Other commands: `b` goes back one page,
`r 12` reads the intro of link 12, `f moth` lists only links containing "moth", `q` gives up.
You get 30 moves.

## Reproducing our results

Step 2 rebuilds our results table from the included logs. To actually rerun a method yourself,
use the commands below. Each one plays 30 games per difficulty level and saves its own logs under
`results/`. Give each rerun its own `--run-name` (as below), so it doesn't skip the games already
in our logs. If a run is interrupted, run the same command again and it continues where it left off.

All runs use the same fixed games (`data/subsets/dev30.json`), a 30-move limit, seed 0, and the
default reasoning effort `low`.

**Greedy, the simple non-AI strategy** (free, ~2 min):
```bash
python scripts/run_eval.py --agent greedy --splits easy,medium,hard --run-name my_greedy
```

**AI with no tools, cheap model** (~$0.30, ~40 min):
```bash
python scripts/run_eval.py --agent bare --model openai/gpt-6-luna --splits easy,medium,hard --workers 4 --run-name my_bare_luna
```

**AI with no tools, stronger model** (~$2.90, ~25 min):
```bash
python scripts/run_eval.py --agent bare --model openai/gpt-6-sol --splits medium,hard --workers 4 --run-name my_bare_sol
```

**Our agent, with tools** (~$0.40, ~35 min):
```bash
python scripts/run_eval.py --agent tool --model openai/gpt-6-luna --splits medium,hard --workers 4 --run-name my_tool_luna
```

**Our agent, with tools and planning** (~$0.45, ~40 min):
```bash
python scripts/run_eval.py --agent tool --model openai/gpt-6-luna --tools all,plan --splits medium,hard --workers 4 --run-name my_tool_plan_luna
```

Then compare everything, including your reruns:

```bash
python scripts/summarize.py --pairwise
```

What to expect (games solved out of 30; for hard games, why the rest failed: going in circles /
stuck in a dead end / still making progress when moves ran out):

| Method | Easy | Medium | Hard | Hard failures |
|---|---|---|---|---|
| Greedy (no AI) | 14 (47%) | 1 (3%) | 0 (0%) | 0 / 22 / 8 |
| AI, no tools, `gpt-6-luna` | 27 (90%) | 15 (50%) | 1 (3%) | 23 / 4 / 2 |
| AI, no tools, `gpt-6-sol` | — | 19 (63%) | 8 (27%) | 19 / 2 / 1 |
| Our agent, `gpt-6-luna` | — | 15 (50%) | 1 (3%) | 10 / 14 / 5 |

AI models don't answer the same way every time, so your numbers will differ by a few games per
level. Two runs of the same configuration differed by 3 medium games. Costs are what OpenRouter
reported for our runs. Times are with 4 games running in parallel (`--workers 4`).

## Troubleshooting

| You see | Fix |
|---|---|
| `ModuleNotFoundError` (e.g. `No module named 'wikiagent'` or `'LLM_wikirace'`) | The environment isn't on. Run `source .venv/bin/activate` in the project folder. |
| `command not found: python` | Same: activate the environment. Inside it, `python` works. |
| `Error: Python 3.10+ is required` | Install a newer Python (Step 1), delete the old environment with `rm -rf .venv`, and redo Step 1. |
| `OPENROUTER_API_KEY is empty` | Paste your key into `.env` (Step 4) and save the file. |
| `401` or `User not found` from OpenRouter | The key is wrong or has a typo. Copy it again from openrouter.ai/keys. |
| `402` or `Insufficient credits` | Add credits to your OpenRouter account. |
| `30 games already done, 0 to run` | That run already exists. Add `--run-name some_new_name` for a fresh one. |
| `... was written with different settings` | You changed a setting but kept the run name. Use a new `--run-name`. |
| Warnings about `HF_TOKEN`, `UNEXPECTED`, or `position_ids` | Harmless. Ignore them. |
| `hf: command not found` during setup | Run `pip install -U huggingface_hub` with the environment on, then `bash scripts/setup.sh` again. |

---

# Details

## Methods compared

| Method | What it does |
|---|---|
| `random` | Uniform random link. Sanity floor. |
| `greedy` | Clicks the link whose title is most similar to the target title (MiniLM embeddings), preferring unvisited pages (Ebrahimi et al., 2025). No LLM. |
| `bare` | The benchmark's exact prompt and answer parsing: one LLM call per move, no tools. |
| `tool` | LLM with tools. Info tools are free in moves; `click_link` and `backtrack` each cost one move. |
| `human` | You, in the terminal: same links, same move budget, no distances shown. |

Tool agent components (`--tools`). `all` means the first five; add planning with `all,plan`:

| Component | Effect |
|---|---|
| `memory` | Visit counts, `[visited]` markers on links, list of dead ends, loop warning |
| `backtrack` | `backtrack(page)`: jump to any earlier page on the path (one move) |
| `rank` | `rank_links(top_k)`: links ranked by embedding similarity to the target |
| `read` | `read_page(index?)`: opening text of the current or a linked article (live Wikipedia API) |
| `lookahead` | `lookahead(index)`: list a linked page's links without moving |
| `plan` | `set_plan(route)`: a route of bridging pages kept across moves, links on it marked `[plan]`. Required before the first move, and again after 5 moves without reaching a new waypoint. |

Ablations, e.g.: `--tools none`, `--tools memory`, `--tools memory,backtrack,rank`.

## All options

`run_eval.py` and `play.py` share most flags:

- `--agent random|greedy|bare|tool|human`
- `--model`: any OpenRouter model as `vendor/model` (e.g. `openai/gpt-6-luna`, `openai/gpt-6-sol`; see
  [openrouter.ai/models](https://openrouter.ai/models)). `claude-*` names go to Anthropic directly
  (`ANTHROPIC_API_KEY`), other names to OpenAI (`OPENAI_API_KEY`, or any compatible endpoint via
  `OPENAI_BASE_URL`). Override with `--provider openrouter|openai|anthropic`.
- `--tools`: tool agent components, see above
- `--splits easy,medium,hard` and `--games dev30|all|0-9|1,5,7` (`run_eval.py`); `--split`, `--game` (`play.py`)
- `--workers N`: games played in parallel
- `--reasoning-effort low|medium|high|none`, `--max-steps 30`, `--embedder sbert|openai|hash`
- `--run-name`, `--no-resume` (overwrite a run), `--player NAME` (human runs)

A human baseline on the same games the agents play:
`python scripts/run_eval.py --agent human --player yourname --splits hard --games 5,13,18`.
Think time per move is logged.

## Metrics

Computed by `scripts/summarize.py` from the trajectory logs:

- **Success rate**: reached the target within 30 moves (the benchmark's budget).
- **Path ratio**: moves used / shortest path length (median). Shown over each method's own wins and over
  the games every compared run solved, since own-wins medians favor methods that only solve easy games.
  `summarize.py --pairwise` compares every pair of runs on the games both played (solved by both / only
  one / neither, and path ratios on the games both solved).
- **Revisits** (clicks onto an already-visited page; backtracks don't count) and **backtracks** per game.
- **Progress**: share of moves that reduced the true distance to the target.
- **Tokens and cost** per game. OpenRouter runs log the real cost; for other providers fill in `configs/pricing.yaml`.
- **Failure type**, checked in this order:
  - `error`: the agent or API raised.
  - `gave_up`: a human player quit.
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
  agents/           random, greedy, bare, tool, human agents
  runner.py         runs games, writes results/<run>/<split>/game_<id>.jsonl
  metrics.py        aggregation and results table
scripts/            setup.sh, check_llm.py, run_eval.py, play.py, summarize.py
results/            trajectory logs of the runs in the report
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
  differ slightly from the snapshot. Texts are cached in `.cache/wiki_text/`, so reruns see the same text.
  Requests are throttled to 2/s and retried on HTTP 429. Before this fix, 44% of reads in our first
  full tool-agent run failed with rate-limit errors; that run was discarded and rerun.
- **Backtracking is ours.** The benchmark engine has no backtrack action, so `wikiagent/env.py`
  reimplements the game on the benchmark's graph, with the same candidate selection rule.
- The benchmark's prompt already includes the visited path. Our `memory` component adds what it
  lacks: revisit counts, visited markers on links, dead ends, and an explicit loop warning.

## References

- Ebrahimi et al. Textual understanding boost in the WikiRace. arXiv:2511.10585, 2025.
- West & Leskovec. Human wayfinding in information networks. WWW 2012.
- Ziomek et al. LLM-WikiRace Benchmark: How far can LLMs plan over real-world knowledge graphs? 2026. [code](https://github.com/JuliuszZiomek/LLM-WikiRace-Benchmark)
