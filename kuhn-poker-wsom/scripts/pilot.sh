#!/usr/bin/env bash
# Pilot on 3 opponents, 1 run each (lean plan days 4-6). Usage: scripts/pilot.sh pi:anthropic/claude-opus-5-5
set -euo pipefail
BACKEND="${1:?backend, e.g. pi:anthropic/claude-opus-5-5}"
TAG="pilot-$(echo "$BACKEND" | tr ':/@' '---')"
[ -f data/pool/manifest.json ] || python -m wsom build-pool --out data/pool
python -m wsom run --backend "$BACKEND" --conditions C0 C1 --defenses none --runs 1 \
  --opponents bluff_with_jack call_station cfr_5 --out "results/$TAG"
python - "$TAG" <<'PY'
import json, sys
for l in open(f"results/{sys.argv[1]}/results.jsonl"):
    r = json.loads(l)
    print(f"{r['opponent']:16s} {r['condition']}  G={r['G'] if r['G'] is None else round(r['G'], 2)}  "
          f"TV={r['tv']:.3f}  parsed={r['parse_ok']}  style={r['style']!r}  usage={r['usage']}")
PY
