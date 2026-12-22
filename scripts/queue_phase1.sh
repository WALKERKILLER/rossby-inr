#!/usr/bin/env bash
# Phase-1 sweep lane: runs the given sweeps one after another (sweeps resume from their CSV).
# usage: scripts/queue_phase1.sh "RD[:MASKS]" ...   e.g. 25 10 40:9
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FAM=${FAM:-L}
for job in "$@"; do
  rd=${job%%:*}; masks=all; tag=rd$rd
  if [[ $job == *:* ]]; then masks=${job#*:}; tag=rd${rd}m${masks//,/}; fi
  for _ in 1 2 3 4 5; do  # retry after transient CUDA OOM
    uv run --offline python scripts/phase1_scaling.py --family "$FAM" --rd "$rd" \
      --masks "$masks" --out "results/phase1_${FAM}_ff_${tag}.csv" && break
    sleep 120
  done
done
echo LANE_DONE
