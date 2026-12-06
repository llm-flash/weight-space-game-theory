#!/usr/bin/env bash
# Full lean-plan experiment. Usage:
#   scripts/run_all.sh mock:noisy                      # offline dry run
#   scripts/run_all.sh pi:anthropic/claude-opus-5-5    # real run (needs ANTHROPIC_API_KEY)
set -euo pipefail
BACKEND="${1:-mock:noisy}"
TAG="$(echo "$BACKEND" | tr ':/@' '---')"
RUNS="${RUNS:-3}"
WORKERS="${WORKERS:-4}"
[ -f data/pool/manifest.json ] || python -m wsom build-pool --out data/pool
[ -f results/baselines/baselines.jsonl ] || python -m wsom baselines --ns 5 20 100 --reps 50 --out results/baselines
python -m wsom run --backend "$BACKEND" --conditions C0 C1 --defenses none permute input_scramble \
  --runs "$RUNS" --workers "$WORKERS" --out "results/$TAG"
python -m wsom report --runs "results/$TAG" --baselines results/baselines/baselines.jsonl --out "results/report-$TAG"
