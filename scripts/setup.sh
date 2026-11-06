#!/usr/bin/env bash
# One-time setup: fetch the LLM-WikiRace benchmark, install deps, download the graph snapshot.
# Run it inside a fresh virtual environment (see README); it installs into the active Python.
# Usage: bash scripts/setup.sh
set -euo pipefail

if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  echo "Error: Python 3.10+ is required, but python3 is $(python3 --version 2>&1) ($(command -v python3))."
  echo "On macOS the built-in python3 is 3.9: install a newer one (e.g. 'brew install python@3.12'),"
  echo "then recreate the venv with it: python3.12 -m venv .venv && source .venv/bin/activate"
  exit 1
fi

if [ -z "${VIRTUAL_ENV:-}" ] && [ -z "${CONDA_PREFIX:-}" ]; then
  echo "Warning: no virtual environment is active; packages will go into $(command -v python3)."
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BENCH_DIR="$ROOT/external/LLM-WikiRace-Benchmark"
BENCH_COMMIT="bfbce71656f41d0cc55f77286492ea88371df133"   # pinned for reproducibility

if [ ! -d "$BENCH_DIR/.git" ]; then
  git clone https://github.com/JuliuszZiomek/LLM-WikiRace-Benchmark.git "$BENCH_DIR"
fi
git -C "$BENCH_DIR" checkout -q "$BENCH_COMMIT"

python3 -m pip install --upgrade pip   # old pips can't install pyproject-only packages in editable mode
python3 -m pip install -e "$BENCH_DIR"
python3 -m pip install -e "$ROOT[dev]"   # [dev] adds pytest

DATA_DIR="$BENCH_DIR/data"
if [ ! -f "$DATA_DIR/wikidata/wiki_graph_sparse_filtered.npz" ]; then
  hf download juliusz-ziomek/LLM-WikiRace-Benchmark wikidata.zip --repo-type dataset --local-dir "$DATA_DIR/"
  unzip -o "$DATA_DIR/wikidata.zip" -d "$DATA_DIR/wikidata/"
fi

# Some versions of the zip contain a nested wikidata/ folder; flatten it if so.
if [ -d "$DATA_DIR/wikidata/wikidata" ]; then
  mv "$DATA_DIR/wikidata/wikidata/"* "$DATA_DIR/wikidata/"
  rmdir "$DATA_DIR/wikidata/wikidata"
fi

echo "Setup done. Next: cp .env.example .env, paste your OPENROUTER_API_KEY, then run python scripts/check_llm.py"
