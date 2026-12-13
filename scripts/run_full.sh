#!/usr/bin/env bash
# One-command runner for the FULL-dataset mode (ratings.csv, ~26M ratings).
#
#   bash scripts/run_full.sh                 # download (if needed) + Exp1 + Exp2 -> results/full/
#   THREADS=2 bash scripts/run_full.sh       # fewer CPU threads (default 4)
#   bash scripts/run_full.sh --exp 1         # extra flags go to: python -m src.full.run_full --help
#   bash scripts/run_full.sh --user-frac 0.05 --out results/full_sample   # quick smoke test
#
# Which parts run (default: everything = Exp1 incl. new models + Exp2 + benchmarks):
#   --only new       only the NEW models (ALS_tuned, SVD_topk_filtered, EASE, ItemKNN_all; results in
#                    results/full/exp1_new_results.*, does not touch exp1_results.*) + benchmarks. Skips Exp2.
#   --only exp       Exp1 + Exp2, no benchmarks          --only bench   only the paper-comparable benchmarks
#   --skip-bench     like default but without benchmarks; --bench-args "--parts a b" passes flags to run_benchmarks
#
# Written for macOS (bash 3.2, Apple Silicon) and Linux. Methods run one at a time, the process
# runs at low priority (nice 10) and, on macOS, under caffeinate so the Mac does not sleep.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
THREADS="${THREADS:-4}"
PYTHON="${PYTHON:-python3}"

export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS NUMBA_NUM_THREADS NUMEXPR_NUM_THREADS; do
  export "$v=$THREADS"
done

echo "== 1/4 environment (.venv) =="
if [ ! -d .venv ]; then
  "$PYTHON" -m venv .venv
fi
# shellcheck disable=SC1091
. .venv/bin/activate
pip install --quiet --upgrade pip || true
pip install --quiet -r requirements.txt

echo "== 2/4 data (~0.95 GB in data/raw/) =="
need=0
for f in ratings.csv links.csv movies_metadata.csv credits.csv keywords.csv; do
  [ -s "data/raw/$f" ] || need=1
done
if [ "$need" = "1" ]; then
  python scripts/download_data.py --source huggingface --full
else
  echo "all raw files already present"
fi
echo "free disk:"; df -h . | tail -1

echo "== 3/4 run (threads=$THREADS) =="
ONLY="all"
BENCH=1
BENCH_ARGS=""
ARGS_STR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --only) ONLY="$2"; shift 2 ;;
    --skip-bench) BENCH=0; shift ;;
    --bench-args) BENCH_ARGS="$2"; shift 2 ;;
    *) ARGS_STR="$ARGS_STR $1"; shift ;;
  esac
done
mkdir -p results/full results/bench
RUNNER=""
if command -v caffeinate >/dev/null 2>&1; then RUNNER="caffeinate -i"; fi
START=$(date +%s)
if [ "$ONLY" = "all" ] || [ "$ONLY" = "exp" ] || [ "$ONLY" = "new" ]; then
  PYONLY=""
  if [ "$ONLY" = "new" ]; then PYONLY="--only new"; fi
  # shellcheck disable=SC2086
  $RUNNER nice -n 10 python -m src.full.run_full --threads "$THREADS" $PYONLY $ARGS_STR 2>&1 | tee results/full/run_full_$ONLY.log
fi
if [ "$ONLY" = "exp" ]; then BENCH=0; fi
if [ "$BENCH" = "1" ] || [ "$ONLY" = "bench" ]; then
  echo "== benchmarks (paper-comparable protocols) =="
  # shellcheck disable=SC2086
  $RUNNER nice -n 10 python -m src.experiment.run_benchmarks --threads "$THREADS" $BENCH_ARGS 2>&1 | tee results/bench/run_bench.log
fi
END=$(date +%s)

echo "== 4/4 done in $((END - START)) s =="
echo "results: results/full/ (exp1_*.md, exp2_*.md, split_stats.json, run_meta.json) and results/bench/*.md"
