#!/usr/bin/env bash
# One-time setup: fetch the LLM-WikiRace benchmark, install deps, download the graph snapshot.
# Usage: bash scripts/setup.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BENCH_DIR="$ROOT/external/LLM-WikiRace-Benchmark"
BENCH_COMMIT="bfbce71656f41d0cc55f77286492ea88371df133"   # pinned for reproducibility

if [ ! -d "$BENCH_DIR/.git" ]; then
  git clone https://github.com/JuliuszZiomek/LLM-WikiRace-Benchmark.git "$BENCH_DIR"
fi
git -C "$BENCH_DIR" checkout -q "$BENCH_COMMIT"

python3 -m pip install -e "$BENCH_DIR"
python3 -m pip install -e "$ROOT"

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

echo "Setup done. Copy .env.example to .env and add your API keys."
