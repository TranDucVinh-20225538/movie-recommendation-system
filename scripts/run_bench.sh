#!/usr/bin/env bash
# Paper-comparable benchmarks only (results/bench/*.md). Same as: bash scripts/run_full.sh --only bench
cd "$(dirname "$0")/.." && exec bash scripts/run_full.sh --only bench "$@"
