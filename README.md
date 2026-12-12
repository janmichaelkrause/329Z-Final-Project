# Code Searches, the LLM Points: a WikiRace agent

Jan Michael Krause, Stanford CS 329Z final project

**WikiRace** is a game: start on one Wikipedia article and reach a target article by clicking
links only. The [LLM-WikiRace](https://arxiv.org/abs/2602.16902) benchmark (Ziomek et al., 2026)
found that language models win short races and lose long ones, mostly by going in circles.

This repo contains an agent that wins the long ones, the baselines it is compared with, and the
log of every game behind the reported numbers. In the agent, **code searches backward** from the
target with Wikipedia's "What links here?" and follows any route it finds. **The LLM is asked one
question**, only on moves where no route is known: which link heads toward the target?

Results with GPT-6 Luna, on all 150 medium (5–6 clicks) and 100 hard (7–8 clicks) races of the
benchmark, with one "What links here?" lookup per move:

| Method | Medium | Hard | LLM calls per hard race |
|---|---|---|---|
| LLM alone | 33% | 3% | 29.5 |
| LLM with scaffolding tools (memory, backtracking, ...) | 31% | 2% | 79.9 |
| LLM runs the backward search itself, as a tool | 75% | 36% | 94.8 |
| Script, no LLM: backward search, else click the biggest page | 71% | 62% | 0 |
| Script with embedding similarity, no LLM | 77% | 62% | 0 |
| **Our agent: code searches, the LLM points** | **95%** | **85%** | 11.3 |

Two things to know when reading these numbers:

- **They are not comparable with the benchmark paper's.** The benchmark shows, on each page, the 50
  links closest to the target, which leaks the answer. We show 50 random links instead. With the
  benchmark's rule the LLM alone scores 59% and 10%, not 33% and 3%.
- **"What links here?" is not part of the standard game.** Without it, the same agent, with the LLM
  recalling linking pages from memory, solves 45% of medium and 5% of hard races.

You need macOS or Linux (on Windows, use [WSL](https://learn.microsoft.com/windows/wsl/install)).
Everything up to "Add an API key" is free.

## 1. Install

Check your Python version first:

```bash
python3 --version
```

You need **3.10 or newer**. On a Mac the built-in version is 3.9, which is too old. Install a newer
one with `brew install python@3.12` (or from [python.org](https://www.python.org/downloads/)), and
type `python3.12` instead of `python3` in the `venv` line below.

Then run these lines one at a time:

```bash
git clone https://github.com/janmichaelkrause/329Z-Final-Project.git
cd 329Z-Final-Project
python3 -m venv .venv
source .venv/bin/activate
bash scripts/setup.sh
```

`setup.sh` takes 3–10 minutes. It downloads the benchmark (pinned to one commit), the Wikipedia link
graph (~100 MB) and the Python packages (~1.5 GB with PyTorch). It prints a lot, including
warnings; that's normal. **It worked if the last line starts with `Setup done.`**

Check the install:

```bash
python -m pytest -q tests
```

**It worked if you see `63 passed`.**

> **Every time you open a new terminal**, go back into the project and turn the environment on
> again before running anything:
> ```bash
> cd 329Z-Final-Project
> source .venv/bin/activate
> ```
> Your prompt then starts with `(.venv)`. Forgetting this is the most common cause of errors.

## 2. Quick start (free, no API key)

**Watch our agent win a race.** This replays a logged game move by move. It needs no key and plays
the same way every time:

```bash
python scripts/replay.py results/guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0/hard/game_019.jsonl --compact --pace 1
```

```
Our agent: code searches backward, 1 lookup per move; openai/gpt-6-luna picks a link when no route is known
KTGR  ->  Basigonia   (shortest path: 7 clicks, budget: 30 moves)

 1  -> Missouri       LLM picks      6 to go    51 found
 2  -> Philippines    LLM picks      6 to go    51 found
 3  -> Pine           LLM picks      5 to go   101 found
 4  -> Lepidoptera    code: route    4 to go   151 found
 ...
 8  -> Basigonia      code: route    0 to go   151 found

Reached the target in 8 moves (shortest possible: 7).
```

The race goes from a Missouri radio station to a genus of moths. "found" is the number of pages
the backward search has found so far. "to go" is the true distance, shown for you; agents never
see it.

**Run the no-LLM script on the same race, live.** It gets lost among radio stations and runs out of
moves, which is the point of the comparison:

```bash
python scripts/play.py --agent landmark --search dive --queries 1 --choice-rule random --split hard --game 19
```

The first run takes about a minute while it loads the graph.

**Rebuild the results table from the included logs:**

```bash
python scripts/summarize.py \
  results/bare_openai-gpt-6-luna_rlow_random50_s0 \
  results/landmark_dive_q1_random50_s0 \
  results/landmark_lmsim_dive_q1_random50_s0 \
  results/guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0
```

You get one row per method and difficulty level, with the success rate, cost and why races failed.
Add `--pairwise` to compare the methods race by race. With no folders named, it summarizes every
run in `results/` (over 100).

**Play a race yourself:**

```bash
python scripts/play.py --agent human --split hard --game 19 --choice-rule random
```

Type a link's number and press Enter to click it. Other commands: `b` goes back one page, `r 12`
reads the intro of link 12, `f moth` lists only links containing "moth", `q` gives up. You get 30
moves.

## 3. Add an API key (needed for the LLM agents)

All LLM runs go through [OpenRouter](https://openrouter.ai), so one key covers every model.

1. Make an account at [openrouter.ai](https://openrouter.ai) and **add a few dollars of credits**
   (Settings → Credits). Keys without credits fail. $5 covers everything in section 5.
2. Create a key at [openrouter.ai/keys](https://openrouter.ai/keys). It starts with `sk-or-`.
3. Create your settings file and paste the key in:
   ```bash
   cp .env.example .env
   ```
   Open `.env` in any text editor. Paste the key right after `OPENROUTER_API_KEY=` on the first
   line, with no spaces or quotes, and save. `.env` is in `.gitignore` and is never uploaded.
4. Test it (costs less than $0.001):
   ```bash
   python scripts/check_llm.py
   ```
   **It worked if the last line is `OK`.**

`.env.example` also has optional entries for calling OpenAI or Anthropic directly, or any
OpenAI-compatible endpoint.

## 4. Run the agent

**One race, live** (about 15 seconds, under $0.001):

```bash
python scripts/play.py --agent guide --model openai/gpt-6-luna --queries 1 --choice-rule random --split hard --game 19
```

It prints each move, like `3 -> Pine  (dist 5)`, where `dist` is the true distance still to go. The
model does not answer the same way every time, so the path can differ from the replay above.

**A batch of races.** `run_eval.py` plays many races and writes one log file per race:

```bash
python scripts/run_eval.py --agent guide --model openai/gpt-6-luna --queries 1 \
  --splits hard --games 0-9 --choice-rule random --workers 4 --run-name my_first_run
```

The options that matter:

| Option | Meaning |
|---|---|
| `--agent` | `guide` (ours), `landmark` (the script), `bare` (LLM alone), `tool`, `greedy`, `random`, `human` |
| `--model` | any OpenRouter model as `vendor/model`, for example `openai/gpt-6-luna` |
| `--queries N` | "What links here?" lookups per move (default 6; the reported setting is 1) |
| `--choice-rule` | which links a page shows: `closest` (the benchmark's rule and the default), `random` (ours), `all` |
| `--splits` | `easy`, `medium`, `hard`, and our longer `extreme`, `extreme2`, comma-separated |
| `--games` | `all`, `dev30` (a fixed 30-race subset and the default), a range `0-9`, or a list `1,5,7` |
| `--workers N` | races played in parallel |
| `--run-name` | folder under `results/`; if omitted, it is built from the settings |

If a run is interrupted, run the same command again and it continues where it stopped.

## 5. Reproduce the evaluation

The logs of our runs are in `results/`, so section 2 already rebuilds the table. To rerun a method
yourself, use the commands below. Each plays all 150 medium and 100 hard races. Keep the
`--run-name`, so the run gets its own folder and doesn't skip the races that are already in our logs.

| Method | Command | Cost | Time |
|---|---|---|---|
| Script, no LLM | `python scripts/run_eval.py --agent landmark --search dive --queries 1 --splits medium,hard --games all --choice-rule random --workers 4 --run-name my_script` | free | 2 min |
| Script with embeddings | `python scripts/run_eval.py --agent landmark --policy lmsim --search dive --queries 1 --splits medium,hard --games all --choice-rule random --workers 4 --run-name my_script_emb` | free | 3 min |
| **Our agent** | `python scripts/run_eval.py --agent guide --model openai/gpt-6-luna --queries 1 --splits medium,hard --games all --choice-rule random --workers 8 --run-name my_agent` | $0.40 | 30 min |
| LLM alone | `python scripts/run_eval.py --agent bare --model openai/gpt-6-luna --splits medium,hard --games all --choice-rule random --workers 8 --run-name my_bare` | $1.20 | 1 h |
| LLM with scaffolding tools | `python scripts/run_eval.py --agent tool --tools all --model openai/gpt-6-luna --splits medium,hard --games all --choice-rule random --workers 8 --run-name my_tools` | $2.00 | 40 min |
| LLM runs the search | `python scripts/run_eval.py --agent tool --tools all,landmarks,notes --model openai/gpt-6-luna --splits medium,hard --games all --choice-rule random --workers 8 --run-name my_llm_search` | $1.60 | 45 min |

Costs are what OpenRouter charged for our runs. Times are our runs' total playing time divided by
the number of workers, so expect them to vary with the API's speed.

Then compare your runs with each other:

```bash
python scripts/summarize.py --pairwise results/my_script results/my_agent results/my_bare
```

**What to expect.** The script's numbers reproduce exactly (71% medium, 62% hard). Runs with an LLM
vary by a few races per level, because the model doesn't answer the same way every time. Two seeds
of our agent with six lookups per move gave the same success rate to within one race.

### The other experiments

Each is the same command with one thing changed:

| Experiment | Change |
|---|---|
| The benchmark's leak | LLM alone with `--choice-rule closest`, `random` and `all` |
| How many lookups | `--queries 0`, `1`, `2`, `3`, `6`, `12`, `24`, for the agent and the script |
| Other models | `--model anthropic/claude-haiku-5.5`, and so on. Add `--max-tokens 16384` for models that reason at length (DeepSeek, Qwen); otherwise they can return empty answers. |
| The standard game, without lookups | `--agent guide --recall`: the LLM recalls which pages link to a page |
| Longer races (9–10 clicks) | `--splits extreme,extreme2 --queries 6` |
| What models remember about links | `python scripts/probe_recall.py --model openai/gpt-6-luna` |

### Tables and figures

Every number in the report comes from the logs through one script:

```bash
pip install -e ".[figures]"      # adds matplotlib
python scripts/make_figures.py   # writes results/report_figures/facts.md and fig1–fig6
```

`facts.md` lists each result with the number of races and a paired significance test.
`scripts/make_paper_figures.py` and `scripts/make_slide_charts.py` draw the figures used in the
report and the slides.

## Troubleshooting

| You see | Fix |
|---|---|
| `ModuleNotFoundError` (for example `No module named 'wikiagent'` or `'LLM_wikirace'`) | The environment isn't on. Run `source .venv/bin/activate` in the project folder. |
| `command not found: python` | Same: activate the environment. Inside it, `python` works. |
| `No module named 'matplotlib'` | Run `pip install -e ".[figures]"`. Only the chart scripts need it. |
| `Error: Python 3.10+ is required` | Install a newer Python (section 1), delete the old environment with `rm -rf .venv`, and redo section 1. |
| `OPENROUTER_API_KEY is empty` | Paste your key into `.env` (section 3) and save the file. |
| `401` or `User not found` from OpenRouter | The key is wrong or has a typo. Copy it again from openrouter.ai/keys. |
| `402` or `Insufficient credits` | Add credits to your OpenRouter account. |
| `N games already done, 0 to run` | That run already exists. Add `--run-name some_new_name` for a fresh one. |
| `... was written with different settings` | You changed a setting but kept the run name. Use a new `--run-name`. |
| `KeyError: 'extreme'` | The longer races are not in the default subset. Add `--games all`. |
| Warnings about `HF_TOKEN`, `UNEXPECTED` or `position_ids` | Harmless. Ignore them. |
| `hf: command not found` during setup | Run `pip install -U huggingface_hub` with the environment on, then `bash scripts/setup.sh` again. |

---

# Details

## How the agent works

The agent keeps a set of *found pages*: pages with a known route to the target, each with its
number of clicks to the target. At the start that is only the target. On every move:

1. **Code looks up one page.** It asks "What links here?" for a found page (first the target) and
   adds up to 50 of the answers to the found set, one click further out. It alternates between the
   found page closest to the target and the one farthest from it.
2. **Code checks the current page.** If it links to a found page, code clicks the one closest to
   the target and follows the route. No LLM call.
3. **Otherwise the LLM picks.** It sees the target, the main found pages and the links on the
   current page, and ranks the links. Code clicks its first choice that hasn't been visited.

The script (`--agent landmark`) is the same loop with step 3 replaced by "click the least-visited
link whose page has the most links". The agent and the script make the same lookups, so any
difference between them is the LLM's choice of link.

## Methods

| `--agent` | What it does |
|---|---|
| `guide` | Our agent, described above. `--recall` replaces the lookups with the LLM's memory. |
| `landmark` | The script: the same backward search, no LLM. `--policy lmsim` or `sim` clicks by embedding similarity instead of page size. |
| `bare` | The benchmark's exact prompt and answer parsing: one LLM call per move, no tools. |
| `tool` | LLM with tools. Info tools are free in moves; `click_link` and `backtrack` each cost one move. |
| `greedy` | Clicks the link whose title is most similar to the target title (MiniLM embeddings), preferring unvisited pages (Ebrahimi et al., 2025). No LLM. |
| `random` | Uniform random link. Sanity floor. |
| `human` | You, in the terminal: same links, same move budget, no distances shown. |

Tool agent components (`--tools`). `all` means the first five, the agent of our original proposal:

| Component | Effect |
|---|---|
| `memory` | Visit counts, `[visited]` markers on links, list of dead ends, loop warning |
| `backtrack` | `backtrack(page)`: jump to any earlier page on the path (one move) |
| `rank` | `rank_links(top_k)`: links ranked by embedding similarity to the target |
| `read` | `read_page(index?)`: opening text of the current or a linked article (live Wikipedia API) |
| `lookahead` | `lookahead(index)`: list a linked page's links without moving |
| `landmarks` | The backward search as a tool: `what_links_here(page)` and a jump to a found page. Add with `all,landmarks`. |
| `notes`, `plan`, `vplan`, `hubs`, `backlinks`, `find`, `frontier`, `autoexpand`, `recall` | Other opt-in components we tried; see `wikiagent/agents/tool_agent.py`. |

Ablations work by listing or removing components: `--tools none`, `--tools memory,backtrack`,
`--tools all,-lookahead`.

## More options

`run_eval.py` and `play.py` share most flags (`play.py` takes `--split` and `--game` for one race).

- `--search bfs|dive`: order of the backward search. `dive` alternates near and far pages and is
  what the agent uses; `bfs` (closest first) is the script's default, so pass `--search dive` to it.
- `--provider openrouter|openai|anthropic`: `vendor/model` names go to OpenRouter; `claude-*` names
  to Anthropic (`ANTHROPIC_API_KEY`); other names to OpenAI (`OPENAI_API_KEY`, or any compatible
  endpoint via `OPENAI_BASE_URL`).
- `--reasoning-effort low|medium|high|none` (default `low`), `--max-tokens` (default 4096),
  `--seed`, `--max-steps 30`, `--max-choices 50`, `--embedder sbert|openai|hash`.
- `--no-resume` overwrites a run; `--player NAME` names a human run.
- `--aim`, `--bridges N`, `--previews N`, `--no-revisit`, `--autopilot`: variants that did not
  improve the agent. They are kept so those results can be reproduced.

`scripts/make_split.py` builds new sets of long races; `scripts/sweep.py` runs several
configurations and models in one go.

## Metrics

Computed by `scripts/summarize.py` from the logs:

- **Success rate**: reached the target within 30 moves (the benchmark's budget).
- **Path ratio**: moves used / shortest path length (median), over each method's own wins and over
  the races every compared run solved.
- **Pairwise** (`--pairwise`): for every pair of runs, the races solved by both, by only one, or by
  neither. The report's significance tests are exact McNemar tests on the "only one" counts.
- **Revisits** (clicks onto an already-visited page) and **backtracks** per race.
- **Progress**: share of moves that reduced the true distance to the target.
- **Tokens and cost** per race. OpenRouter runs log the real cost; for other providers fill in
  `configs/pricing.yaml`.
- **Failure type**, checked in this order:
  - `error`: the agent or API raised.
  - `gave_up`: a human player quit.
  - `loop`: some page was entered by a click 3 or more times.
  - `dead_end`: not looping, but no new closest distance to the target in the last 10 moves.
  - `step_limit`: still making progress when the moves ran out.

## Repo layout

```
wikiagent/
  env.py            the game on the benchmark's graph: display rules, lookups, backtracking
  data.py           graph, splits, fixed subsets
  agents/
    guide.py        our agent
    baselines.py    random, greedy, bare LLM, and the script (LandmarkSearchAgent)
    tool_agent.py   LLM with tools
    human.py        terminal player
  recall.py         linking pages recalled by an LLM (the standard game)
  tools.py          memory summary, similarity ranking, lookahead, page reading
  embeddings.py     sbert / openai / hash title embedders with disk cache
  llm.py            OpenRouter / OpenAI / Anthropic chat client with tool calling and cost
  runner.py         runs races, writes results/<run>/<split>/game_<id>.jsonl
  metrics.py        aggregation, failure types, paired tests
scripts/            setup, run_eval, play, replay, summarize, figures
results/            logs of every run; report_figures/ has facts.md and the figures
data/splits/        our longer races (extreme, extreme2)
data/subsets/       dev30, the fixed 30-race subset
configs/            pricing.yaml
tests/              offline tests on a toy graph
```

Each log file has a `game` header (start, target, shortest path), one `step` line per move (pages,
true distances, who chose the move, the model's text and tool calls, tokens) and a final `result`
line. Run folders are named after their settings, for example
`guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0`: agent, model, reasoning effort, search order,
one lookup per move, 50 random links, seed 0.

## Notes on the environment

- **The benchmark's display rule leaks distance.** When a page has more than 50 links, the
  benchmark shows the 50 with the shortest true distance to the target, shuffled. A link that makes
  progress is therefore always on screen. `--choice-rule random` shows a random 50 and
  `--choice-rule all` shows every link.
- **The lookups go beyond the standard game.** So do two smaller things the code uses: the number
  of links on a page, and clicking any link of the current page when it follows a route, not only
  the 50 shown. With all links shown, the results are the same.
- **The graph has titles and links only.** It has 549,232 pages and 41.3 million links. `read_page`
  fetches live Wikipedia text, which can differ slightly from the snapshot. Texts are cached in
  `.cache/wiki_text/`.
- **Backtracking is ours.** The benchmark engine has no backtrack action, so `wikiagent/env.py`
  reimplements the game on the benchmark's graph, with the same display rule by default.

## References

- Ebrahimi et al. Textual understanding boost in the WikiRace. arXiv:2511.10585, 2025.
- West & Leskovec. Human wayfinding in information networks. WWW 2012.
- Ziomek et al. LLM-WikiRace Benchmark: How far can LLMs plan over real-world knowledge graphs? arXiv:2602.16902, 2026. [code](https://github.com/JuliuszZiomek/LLM-WikiRace-Benchmark)
