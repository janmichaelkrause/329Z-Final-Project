# Run logs

Every race played for this project, one folder per run. The numbers in the report, the slides and
[`report_figures/facts.md`](report_figures/facts.md) are computed from these files.

## How a run folder is laid out

```
<run>/config.json                 the settings of the run
<run>/<split>/game_<id>.jsonl     one file per race
```

Each race file has one JSON object per line: a `game` header (start, target, shortest path,
settings), one `step` per move (from, to, the true distance before and after, who chose the move,
the model's answer, tokens and cost) and a final `result` (solved or not, why it failed, moves,
time).

To turn folders into a table: `python scripts/summarize.py results/<run> results/<run> ...`
(add `--pairwise` for race-by-race comparisons). To watch one race:
`python scripts/replay.py results/<run>/<split>/game_<id>.jsonl --compact`.

## How folders are named

The name lists the settings that differ from the defaults, for example
`guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0`:

| Part | Meaning |
|---|---|
| `guide`, `landmark`, `bare`, `tool`, `greedy`, `random` | the agent: ours, the no-LLM script, LLM alone, LLM with tools, embedding greedy, random |
| `openai-gpt-6-luna` | the model, if any |
| `rlow` | reasoning effort low |
| `all+landmarks+notes` | the tool agent's components |
| `dive` | near–far order for the backward search (without it: closest first) |
| `q1`, `q24` | "What links here?" lookups per move (no `q`: 6) |
| `lmsim`, `sim`, `hub` | the script's rule when no route is known: embedding similarity, or the biggest page (default) |
| `recall` | linking pages recalled by the LLM instead of looked up (the standard game) |
| `aim`, `b20`, `p3`, `norev`, `auto` | agent variants (the LLM picks lookups, proposes pages, previews pages, no revisits, autopilot) |
| `random50`, `alllinks`, nothing | links shown per page: 50 random, all, or the benchmark's 50 closest |
| `s0`, `s1` | seed |

Runs on `dev30` played a fixed subset of 30 races per level; the others played all races
(easy 200, medium 150, hard 100, extreme 100, extreme2 100). Some runs played only some levels.

## The runs behind the report

All with GPT-6 Luna and 50 random links unless stated.

**Main results, one lookup per move** (150 medium, 100 hard races)

| Method | Medium | Hard | Folder |
|---|---|---|---|
| LLM alone | 33% | 3% | [`bare_openai-gpt-6-luna_rlow_random50_s0`](bare_openai-gpt-6-luna_rlow_random50_s0/) |
| LLM with scaffolding tools | 31% | 2% | [`tool_openai-gpt-6-luna_rlow_all_random50_s0`](tool_openai-gpt-6-luna_rlow_all_random50_s0/) |
| LLM runs the search as a tool | 75% | 36% | [`tool_openai-gpt-6-luna_rlow_all+landmarks+notes_random50_s0`](tool_openai-gpt-6-luna_rlow_all+landmarks+notes_random50_s0/) |
| Script, no LLM | 71% | 62% | [`landmark_dive_q1_random50_s0`](landmark_dive_q1_random50_s0/) |
| Script with embedding similarity | 77% | 62% | [`landmark_lmsim_dive_q1_random50_s0`](landmark_lmsim_dive_q1_random50_s0/) |
| **Our agent** | **95%** | **85%** | [`guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0`](guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0/) |

**The benchmark's leak** (LLM alone, by which links are shown)

| Model | Benchmark's 50 closest | 50 random | All links |
|---|---|---|---|
| GPT-6 Luna | [`bare_openai-gpt-6-luna_rlow_s0`](bare_openai-gpt-6-luna_rlow_s0/) | [`bare_openai-gpt-6-luna_rlow_random50_s0`](bare_openai-gpt-6-luna_rlow_random50_s0/) | [`bare_openai-gpt-6-luna_rlow_alllinks_s0`](bare_openai-gpt-6-luna_rlow_alllinks_s0/) (dev30) |
| GPT-6 Sol (dev30) | [`bare_openai-gpt-6-sol_rlow_s0`](bare_openai-gpt-6-sol_rlow_s0/) | [`bare_openai-gpt-6-sol_rlow_random50_s0`](bare_openai-gpt-6-sol_rlow_random50_s0/) | [`bare_openai-gpt-6-sol_rlow_alllinks_s0`](bare_openai-gpt-6-sol_rlow_alllinks_s0/) |

**Who picks the link when no route is known** (hard, one lookup per move): the biggest page
[`landmark_dive_q1_random50_s0`](landmark_dive_q1_random50_s0/), embedding similarity to the target and the found pages
[`landmark_lmsim_dive_q1_random50_s0`](landmark_lmsim_dive_q1_random50_s0/), similarity to the target only
[`landmark_sim_dive_q1_random50_s0`](landmark_sim_dive_q1_random50_s0/), the LLM [`guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0`](guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0/).

**Seven models** (hard, one lookup per move): `guide_<model>_rlow_dive_q1_random50_s0` for each
model, and the model alone in `bare_<model>_rlow_random50_s0` (dev30, except Luna).

| Model | In our agent | Alone |
|---|---|---|
| Qwen4 35B-A3B | [`guide_qwen-qwen4-35b-a3b_rlow_dive_q1_random50_s0`](guide_qwen-qwen4-35b-a3b_rlow_dive_q1_random50_s0/) | [`bare_qwen-qwen4-35b-a3b_rlow_random50_s0`](bare_qwen-qwen4-35b-a3b_rlow_random50_s0/) |
| Claude Haiku 5.5 | [`guide_anthropic-claude-haiku-5.5_rlow_dive_q1_random50_s0`](guide_anthropic-claude-haiku-5.5_rlow_dive_q1_random50_s0/) | [`bare_anthropic-claude-haiku-5.5_rlow_random50_s0`](bare_anthropic-claude-haiku-5.5_rlow_random50_s0/) |
| DeepSeek V4.1 Flash | [`guide_deepseek-deepseek-v4.1-flash_rlow_dive_q1_random50_s0`](guide_deepseek-deepseek-v4.1-flash_rlow_dive_q1_random50_s0/) | [`bare_deepseek-deepseek-v4.1-flash_rlow_random50_s0`](bare_deepseek-deepseek-v4.1-flash_rlow_random50_s0/) |
| GPT-6 Luna | [`guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0`](guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0/) | [`bare_openai-gpt-6-luna_rlow_random50_s0`](bare_openai-gpt-6-luna_rlow_random50_s0/) |
| Claude Sonnet 5.5 | [`guide_anthropic-claude-sonnet-5.5_rlow_dive_q1_random50_s0`](guide_anthropic-claude-sonnet-5.5_rlow_dive_q1_random50_s0/) | [`bare_anthropic-claude-sonnet-5.5_rlow_random50_s0`](bare_anthropic-claude-sonnet-5.5_rlow_random50_s0/) |
| Gemini 4 Hydrogen | [`guide_google-gemini-4-hydrogen_rlow_dive_q1_random50_s0`](guide_google-gemini-4-hydrogen_rlow_dive_q1_random50_s0/) | [`bare_google-gemini-4-hydrogen_rlow_random50_s0`](bare_google-gemini-4-hydrogen_rlow_random50_s0/) |
| GPT-6 Sol | [`guide_openai-gpt-6-sol_rlow_dive_q1_random50_s0`](guide_openai-gpt-6-sol_rlow_dive_q1_random50_s0/) | [`bare_openai-gpt-6-sol_rlow_random50_s0`](bare_openai-gpt-6-sol_rlow_random50_s0/) |

**Lookups per move** (hard): our agent in `guide_openai-gpt-6-luna_rlow_dive_q<N>_random50_s0` and
the script in `landmark_dive_q<N>_random50_s0`, for N = 0, 1, 2, 3, 12, 24. Six lookups has no
`q` in the name: [`guide_openai-gpt-6-luna_rlow_dive_random50_s0`](guide_openai-gpt-6-luna_rlow_dive_random50_s0/) and [`landmark_dive_random50_s0`](landmark_dive_random50_s0/).

**Design decisions** (hard, one lookup per move)

| Variant | Folder |
|---|---|
| Script, closest-first lookups | [`landmark_q1_random50_s0`](landmark_q1_random50_s0/) |
| Script, near–far lookups | [`landmark_dive_q1_random50_s0`](landmark_dive_q1_random50_s0/) |
| Agent, the LLM also picks the lookups | [`guide_openai-gpt-6-luna_rlow_dive_aim_q1_random50_s0`](guide_openai-gpt-6-luna_rlow_dive_aim_q1_random50_s0/) |
| Agent, the LLM also proposes pages near the target | [`guide_openai-gpt-6-luna_rlow_dive_b20_q1_random50_s0`](guide_openai-gpt-6-luna_rlow_dive_b20_q1_random50_s0/) |
| Agent, three linked pages previewed per move | [`guide_openai-gpt-6-luna_rlow_dive_p3_q1_random50_s0`](guide_openai-gpt-6-luna_rlow_dive_p3_q1_random50_s0/) |

**The standard game, no lookups**: our agent with recalled linking pages
[`guide_openai-gpt-6-luna_rlow_recall_dive_random50_s0`](guide_openai-gpt-6-luna_rlow_recall_dive_random50_s0/) (also Gemini and Sol on dev30:
[`guide_google-gemini-4-hydrogen_rlow_recall_dive_random50_s0`](guide_google-gemini-4-hydrogen_rlow_recall_dive_random50_s0/),
[`guide_openai-gpt-6-sol_rlow_recall_dive_random50_s0`](guide_openai-gpt-6-sol_rlow_recall_dive_random50_s0/)). The probe of which linking pages each
model can name is in [`recall_probe/`](recall_probe/), one file per model, from
`scripts/probe_recall.py`.

**Longer races (9–10 clicks)**, splits `extreme` and `extreme2`: our agent with six lookups
[`guide_openai-gpt-6-luna_rlow_dive_random50_s0`](guide_openai-gpt-6-luna_rlow_dive_random50_s0/) and 24 [`guide_openai-gpt-6-luna_rlow_dive_q24_random50_s0`](guide_openai-gpt-6-luna_rlow_dive_q24_random50_s0/);
the script with six [`landmark_dive_random50_s0`](landmark_dive_random50_s0/), 24 [`landmark_dive_q24_random50_s0`](landmark_dive_q24_random50_s0/) and one
[`landmark_dive_q1_random50_s0`](landmark_dive_q1_random50_s0/); seed 1 in the `_s1` folders; the `norev` variant in
[`guide_openai-gpt-6-luna_rlow_dive_norev_random50_s0`](guide_openai-gpt-6-luna_rlow_dive_norev_random50_s0/); GPT-6 Sol and Qwen in
[`guide_openai-gpt-6-sol_rlow_dive_random50_s0`](guide_openai-gpt-6-sol_rlow_dive_random50_s0/) and [`guide_qwen-qwen4-35b-a3b_rlow_dive_random50_s0`](guide_qwen-qwen4-35b-a3b_rlow_dive_random50_s0/).

**Robustness with six lookups per move**: seed 1 [`guide_openai-gpt-6-luna_rlow_dive_random50_s1`](guide_openai-gpt-6-luna_rlow_dive_random50_s1/),
all links [`guide_openai-gpt-6-luna_rlow_dive_alllinks_s0`](guide_openai-gpt-6-luna_rlow_dive_alllinks_s0/), the benchmark's 50 closest
[`guide_openai-gpt-6-luna_rlow_dive_s0`](guide_openai-gpt-6-luna_rlow_dive_s0/), and the script under the same settings
([`landmark_dive_random50_s1`](landmark_dive_random50_s1/), [`landmark_dive_alllinks_s0`](landmark_dive_alllinks_s0/), [`landmark_dive_s0`](landmark_dive_s0/)).

**The example races**: KTGR → Basigonia is hard race 19, `hard/game_019.jsonl` in the main-table
folders. Safiabad → Kajgana, the LLM alone going in circles, is
[`bare_openai-gpt-6-luna_rlow_random50_s0/extreme/game_000.jsonl`](bare_openai-gpt-6-luna_rlow_random50_s0/extreme/game_000.jsonl).

## Earlier runs

The other folders record how the project got here. They are kept for completeness; the final
results don't depend on them.

- **The original proposal**: the tool agent under the benchmark's rule and under all links
  (`tool_openai-gpt-6-luna_rlow_all_s0`, `tool_openai-gpt-6-luna_rlow_all_alllinks_s0`), and the
  `greedy_*` and `random_*` baselines.
- **Tool components we tried and dropped**: `tool_*` runs with `plan`, `vplan`, `hubs`,
  `backlinks`, `find`, `notes`, `frontier`, mostly on dev30.
- **The first version of the split agent** (`tool_*autoexpand*`): code ran the search and the LLM
  moved, as a tool agent. The `guide` agent replaced it.
- **The script with the older closest-first search** (`landmark_*` without `dive`), including the
  budget curve up to 96 lookups.
- **Earlier recall attempts**: `tool_*recall*`.

## Every run

Races solved out of races played, per level. Generated from the folders on 2026-12-11; run
`scripts/summarize.py` for the full metrics.

| Folder | Links shown | Easy | Medium | Hard | Extreme | Extreme2 |
|---|---|---|---|---|---|---|
| `bare_anthropic-claude-haiku-5.5_rlow_random50_s0` | 50 random |  | 6/30 | 0/30 |  |  |
| `bare_anthropic-claude-sonnet-5.5_rlow_random50_s0` | 50 random |  |  | 2/30 |  |  |
| `bare_deepseek-deepseek-v4.1-flash_rlow_random50_s0` | 50 random |  | 10/30 | 1/30 |  |  |
| `bare_google-gemini-4-hydrogen_rlow_random50_s0` | 50 random |  |  | 2/30 |  |  |
| `bare_openai-gpt-6-luna_rlow_alllinks_s0` | all | 22/30 | 12/30 | 1/30 |  |  |
| `bare_openai-gpt-6-luna_rlow_random50_s0` | 50 random | 23/30 | 49/150 | 3/100 | 3/100 |  |
| `bare_openai-gpt-6-luna_rlow_s0` | 50 closest | 27/30 | 88/150 | 10/100 |  |  |
| `bare_openai-gpt-6-sol_rlow_alllinks_s0` | all |  | 15/30 | 3/30 |  |  |
| `bare_openai-gpt-6-sol_rlow_random50_s0` | 50 random |  | 13/30 | 2/30 |  |  |
| `bare_openai-gpt-6-sol_rlow_s0` | 50 closest |  | 19/30 | 8/30 |  |  |
| `bare_qwen-qwen4-35b-a3b_rlow_random50_s0` | 50 random |  | 7/30 | 0/30 |  |  |
| `greedy_sbert_hub_random50_s0` | 50 random | 9/200 | 0/150 | 0/100 |  |  |
| `greedy_sbert_hub_s0` | 50 closest | 36/200 | 0/150 | 0/100 |  |  |
| `greedy_sbert_hybrid0.4_random50_s0` | 50 random | 18/200 | 0/150 | 0/100 |  |  |
| `greedy_sbert_hybrid0.4_s0` | 50 closest | 89/200 | 8/150 | 0/100 |  |  |
| `greedy_sbert_random50_s0` | 50 random | 28/200 | 0/150 | 0/100 |  |  |
| `greedy_sbert_s0` | 50 closest | 81/200 | 8/150 | 0/100 |  |  |
| `guide_anthropic-claude-haiku-5.5_rlow_dive_q1_random50_s0` | 50 random |  |  | 84/100 |  |  |
| `guide_anthropic-claude-sonnet-5.5_rlow_dive_q1_random50_s0` | 50 random |  |  | 86/100 |  |  |
| `guide_deepseek-deepseek-v4.1-flash_rlow_dive_q1_random50_s0` | 50 random |  |  | 81/100 |  |  |
| `guide_google-gemini-4-hydrogen_rlow_dive_q1_random50_s0` | 50 random |  |  | 86/100 |  |  |
| `guide_google-gemini-4-hydrogen_rlow_recall_dive_random50_s0` | 50 random |  | 19/30 | 3/30 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_aim_q1_random50_s0` | 50 random |  |  | 78/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_aim_q2_random50_s0` | 50 random |  |  | 86/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_alllinks_s0` | all |  | 149/150 | 98/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_b20_q0_random50_s0` | 50 random |  |  | 19/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_b20_q1_random50_s0` | 50 random |  | 144/150 | 84/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_b20_random50_s0` | 50 random |  | 148/150 | 98/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_norev_q24_random50_s0` | 50 random |  |  |  | 100/100 | 99/100 |
| `guide_openai-gpt-6-luna_rlow_dive_norev_random50_s0` | 50 random |  | 149/150 | 98/100 | 98/100 | 93/100 |
| `guide_openai-gpt-6-luna_rlow_dive_p3_q0_random50_s0` | 50 random |  |  | 16/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_p3_q1_random50_s0` | 50 random |  |  | 85/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_q0_random50_s0` | 50 random |  |  | 14/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_q12_random50_s0` | 50 random |  | 149/150 | 99/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_q1_random50_s0` | 50 random |  | 142/150 | 85/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_q24_random50_s0` | 50 random |  | 149/150 | 100/100 | 97/100 | 99/100 |
| `guide_openai-gpt-6-luna_rlow_dive_q24_random50_s1` | 50 random |  |  |  | 99/100 |  |
| `guide_openai-gpt-6-luna_rlow_dive_q2_random50_s0` | 50 random |  | 147/150 | 90/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_q3_random50_s0` | 50 random |  | 148/150 | 92/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_dive_random50_s0` | 50 random | 200/200 | 149/150 | 98/100 | 96/100 | 93/100 |
| `guide_openai-gpt-6-luna_rlow_dive_random50_s1` | 50 random |  | 149/150 | 98/100 | 97/100 |  |
| `guide_openai-gpt-6-luna_rlow_dive_s0` | 50 closest |  | 149/150 | 98/100 |  |  |
| `guide_openai-gpt-6-luna_rlow_recall_dive_random50_s0` | 50 random |  | 68/150 | 5/100 |  |  |
| `guide_openai-gpt-6-sol_rlow_dive_q1_random50_s0` | 50 random |  |  | 89/100 |  |  |
| `guide_openai-gpt-6-sol_rlow_dive_random50_s0` | 50 random |  |  |  | 95/100 |  |
| `guide_openai-gpt-6-sol_rlow_recall_dive_random50_s0` | 50 random |  | 17/30 | 0/30 |  |  |
| `guide_qwen-qwen4-35b-a3b_rlow_dive_q1_random50_s0` | 50 random |  |  | 86/100 |  |  |
| `guide_qwen-qwen4-35b-a3b_rlow_dive_random50_s0` | 50 random | 200/200 | 148/150 | 98/100 | 89/100 |  |
| `landmark_alllinks_s0` | all | 197/200 | 136/150 | 80/100 |  |  |
| `landmark_dive_alllinks_s0` | all |  | 142/150 | 94/100 |  |  |
| `landmark_dive_q0_random50_s0` | 50 random |  |  | 0/100 |  |  |
| `landmark_dive_q12_random50_s0` | 50 random |  | 148/150 | 97/100 |  |  |
| `landmark_dive_q1_random50_s0` | 50 random |  | 107/150 | 62/100 | 50/100 | 49/100 |
| `landmark_dive_q24_random50_s0` | 50 random |  | 148/150 | 100/100 | 99/100 | 98/100 |
| `landmark_dive_q24_random50_s1` | 50 random |  |  |  | 100/100 |  |
| `landmark_dive_q2_random50_s0` | 50 random |  | 120/150 | 74/100 |  |  |
| `landmark_dive_q3_random50_s0` | 50 random |  | 127/150 | 82/100 |  |  |
| `landmark_dive_random50_s0` | 50 random | 198/200 | 142/150 | 94/100 | 92/100 | 88/100 |
| `landmark_dive_random50_s1` | 50 random |  | 140/150 | 91/100 | 91/100 |  |
| `landmark_dive_s0` | 50 closest |  | 149/150 | 97/100 |  |  |
| `landmark_lmsim_dive_q1_random50_s0` | 50 random |  | 115/150 | 62/100 |  |  |
| `landmark_lmsim_dive_random50_s0` | 50 random |  | 141/150 | 90/100 | 80/100 | 77/100 |
| `landmark_lmsim_random50_s0` | 50 random | 195/200 | 132/150 | 73/100 |  |  |
| `landmark_q0_random50_s0` | 50 random |  | 1/150 | 0/100 |  |  |
| `landmark_q12_random50_s0` | 50 random |  | 139/150 | 88/100 |  |  |
| `landmark_q1_random50_s0` | 50 random |  | 71/150 | 29/100 |  |  |
| `landmark_q24_random50_s0` | 50 random |  | 140/150 | 92/100 |  |  |
| `landmark_q2_random50_s0` | 50 random |  | 94/150 | 42/100 |  |  |
| `landmark_q3_random50_s0` | 50 random |  | 117/150 | 58/100 |  |  |
| `landmark_q48_random50_s0` | 50 random |  | 142/150 | 92/100 |  |  |
| `landmark_q96_random50_s0` | 50 random |  | 143/150 | 93/100 |  |  |
| `landmark_random50_s0` | 50 random | 195/200 | 134/150 | 79/100 |  |  |
| `landmark_random50_s1` | 50 random | 196/200 | 128/150 | 79/100 |  |  |
| `landmark_s0` | 50 closest | 199/200 | 138/150 | 84/100 |  |  |
| `landmark_sim_dive_q1_random50_s0` | 50 random |  | 100/150 | 55/100 |  |  |
| `landmark_sim_random50_s0` | 50 random | 197/200 | 127/150 | 73/100 |  |  |
| `random_random50_s0` | 50 random | 0/200 | 0/150 | 0/100 |  |  |
| `random_s0` | 50 closest | 6/200 | 0/150 | 0/100 |  |  |
| `tool_anthropic-claude-haiku-5.5_rlow_all+autoexpand+notes_random50_s0` | 50 random | 64/64 | 143/150 | 89/100 |  |  |
| `tool_anthropic-claude-haiku-5.5_rlow_all+autoexpand+notes_random50_s1` | 50 random |  | 28/28 |  |  |  |
| `tool_anthropic-claude-sonnet-5.5_rlow_all+autoexpand+notes_random50_s0` | 50 random |  |  | 30/30 |  |  |
| `tool_deepseek-deepseek-v4.1-flash_rlow_all+autoexpand+notes_random50_s0` | 50 random |  | 143/150 | 92/100 |  |  |
| `tool_google-gemini-4-hydrogen_rlow_all+autoexpand+notes_random50_s0` | 50 random |  |  | 29/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_alllinks_s0` | all |  | 30/30 | 29/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_dive_auto_q1_random50_s0` | 50 random |  |  | 86/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_dive_auto_q24_random50_s0` | 50 random |  |  | 100/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_dive_auto_random50_s0` | 50 random |  | 149/150 | 98/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_dive_q1_random50_s0` | 50 random |  |  | 85/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_dive_q24_random50_s0` | 50 random |  | 149/150 | 100/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_dive_random50_s0` | 50 random |  | 149/150 | 98/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_q0_random50_s0` | 50 random |  |  | 14/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_q1_random50_s0` | 50 random |  |  | 78/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_q24_random50_s0` | 50 random |  |  | 92/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_q2_random50_s0` | 50 random |  |  | 83/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_q3_random50_s0` | 50 random |  |  | 87/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_random50_s0` | 50 random | 79/79 | 141/150 | 91/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_random50_s1` | 50 random |  | 143/150 | 94/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+autoexpand+notes_s0` | 50 closest |  | 30/30 | 30/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+backlinks_random50_s0` | 50 random |  | 13/30 | 1/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+backlinks_s0` | 50 closest |  | 25/30 | 6/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+find_random50_s0` | 50 random |  | 9/30 | 0/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+frontier+notes_random50_s0` | 50 random |  | 135/150 | 76/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+hubs+backlinks+vplan+notes_random50_s0` | 50 random |  | 14/30 | 1/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+hubs+backlinks+vplan+notes_s0` | 50 closest |  | 23/30 | 10/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+hubs_s0` | 50 closest |  | 12/30 | 4/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+landmarks+notes_alllinks_s0` | all |  | 25/30 | 14/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+landmarks+notes_random50_s0` | 50 random |  | 112/150 | 36/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+landmarks_random50_s0` | 50 random |  | 22/30 | 7/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+notes_s0` | 50 closest |  | 16/30 | 3/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+plan_s0` | 50 closest |  | 12/30 | 0/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+recall+notes_arrivalcheck_random50_s0` | 50 random |  | 11/30 | 0/4 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+recall+notes_random50_s0` | 50 random |  | 12/30 | 1/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all+vplan_s0` | 50 closest |  | 13/30 | 0/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all_alllinks_s0` | all |  | 13/30 | 0/30 |  |  |
| `tool_openai-gpt-6-luna_rlow_all_random50_s0` | 50 random | 19/30 | 47/150 | 2/100 |  |  |
| `tool_openai-gpt-6-luna_rlow_all_s0` | 50 closest | 28/30 | 81/150 | 10/100 |  |  |
| `tool_openai-gpt-6-sol_rlow_all+autoexpand+notes_random50_s0` | 50 random |  | 30/30 | 30/30 |  |  |
| `tool_openai-gpt-6-sol_rlow_all+landmarks+notes_random50_s0` | 50 random |  |  | 20/30 |  |  |
| `tool_qwen-qwen4-35b-a3b_rlow_all+autoexpand+notes_random50_s0` | 50 random | 60/60 | 142/150 | 89/100 |  |  |
| `tool_qwen-qwen4-35b-a3b_rlow_all+autoexpand+notes_random50_s1` | 50 random |  | 25/25 |  |  |  |
