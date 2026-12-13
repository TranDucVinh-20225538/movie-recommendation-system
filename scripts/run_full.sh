#!/usr/bin/env bash
# One-command runner for the FULL-dataset mode (ratings.csv, ~26M ratings).
#
#   bash scripts/run_full.sh                 # download (if needed) + Exp1 + Exp2 -> results/full/
#   THREADS=2 bash scripts/run_full.sh       # fewer CPU threads (default 4)
#   bash scripts/run_full.sh --exp 1         # extra flags go to: python -m src.full.run_full --help
#   bash scripts/run_full.sh --user-frac 0.05 --out results/full_sample   # quick smoke test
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
mkdir -p results/full
LOG="results/full/run_full.log"
START=$(date +%s)
if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -i nice -n 10 python -m src.full.run_full --threads "$THREADS" "$@" 2>&1 | tee "$LOG"
else
  nice -n 10 python -m src.full.run_full --threads "$THREADS" "$@" 2>&1 | tee "$LOG"
fi
END=$(date +%s)

echo "== 4/4 done in $((END - START)) s =="
echo "results: results/full/ (exp1_results.md, exp2_results.md, split_stats.json, run_meta.json, $LOG)"
