"""CLI for the full-dataset mode:  python -m src.full.run_full [options]   (or: bash scripts/run_full.sh)

Thread env vars are set BEFORE numpy is imported (so BLAS / numba / OpenMP respect --threads).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    from src import config  # light import (no numpy)

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", choices=("1", "2", "both"), default="both")
    p.add_argument("--raw-dir", default=str(config.DATA_RAW), help="dir with ratings.csv, links.csv, movies_metadata.csv, credits.csv, keywords.csv")
    p.add_argument("--out", default=str(config.FULL_RESULTS_DIR), help="results dir (default results/full)")
    p.add_argument("--threads", type=int, default=config.FULL_THREADS, help="CPU threads for BLAS/numba/implicit (default %(default)s)")
    p.add_argument("--min-user", type=int, default=config.FULL_MIN_USER_RATINGS)
    p.add_argument("--min-item", type=int, default=config.FULL_MIN_ITEM_RATINGS)
    p.add_argument("--topk-users", type=int, default=config.FULL_TOPK_EVAL_USERS, help="size of the sampled Top-K evaluation user set")
    p.add_argument("--knn-items", type=int, default=config.FULL_ITEMKNN_ITEMS, help="item-kNN restricted to the N most popular items")
    p.add_argument("--svd-epochs", type=int, default=config.FULL_SVD_EPOCHS)
    p.add_argument("--user-frac", type=float, default=None, help="SMOKE TEST: keep this random fraction of users (all their ratings)")
    p.add_argument("--max-rows", type=int, default=None, help="SMOKE TEST: read only the first N rows of ratings.csv")
    p.add_argument("--only", choices=("all", "new"), default="all", help="new: only Popular + the new models (ALS_tuned, SVD filtered, EASE, ItemKNN_all), Exp1 only, results in exp1_new_results.*")
    p.add_argument("--exp2-modes", nargs="+", choices=("first", "last", "random"), default=["random", "last"], help="how Exp2 picks the x%% of each user's train history")
    p.add_argument("--skip-ease", action="store_true")
    p.add_argument("--skip-als", action="store_true")
    p.add_argument("--skip-svd", action="store_true")
    p.add_argument("--skip-itemknn", action="store_true")
    p.add_argument("--skip-content", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    t = str(max(1, args.threads))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = t
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=args.threads):
        from src.full.pipeline import run

        run(args)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main()
