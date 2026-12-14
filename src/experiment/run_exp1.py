from __future__ import annotations

import json

import pandas as pd

from src import config
from src.experiment.common import (
    format_markdown_table,
    load_or_preprocess,
    run_all_models,
    save_results_table,
    save_split_stats,
)
from src.experiment.tune import apply_tuned_params, tune_hyperparameters
from src.utils import set_seed


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Exp1: ratings_small (default) or the FULL ratings.csv")
    ap.add_argument("--dataset", choices=("small", "full"), default="small")
    args, rest = ap.parse_known_args(argv)
    if args.dataset == "full":
        # full mode: results go to results/full/ ; extra flags are passed to src.full.run_full
        from src.full.run_full import main as full_main

        full_main(["--exp", "1", *rest])
        return
    set_seed(config.RANDOM_SEED)
    _ratings, movies, bundle = load_or_preprocess(with_val=True)
    stats = save_split_stats(bundle)

    tuned = tune_hyperparameters(bundle)
    apply_tuned_params(tuned)
    stats["tuned_params"] = tuned

    rows, timings = run_all_models(bundle.train, bundle.test_warm, movies)
    for row in rows:
        base = row["method"].replace("_topk", "")
        row["train_seconds"] = timings.get(row["method"], timings.get(base, None))

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    save_results_table(rows, config.RESULTS_DIR / "exp1_results.csv")
    md = format_markdown_table(df, "Exp1 — method comparison (per-user temporal split)")
    md += "\n### Training time (seconds)\n\n```json\n"
    md += json.dumps(timings, indent=2) + "\n```\n\n"
    md += "### Split / tuning\n\n```json\n"
    md += json.dumps(stats, indent=2) + "\n```\n"
    (config.RESULTS_DIR / "exp1_results.md").write_text(md, encoding="utf-8")
    with open(config.RESULTS_DIR / "exp1_timings.json", "w") as f:
        json.dump(timings, f, indent=2)

    print("Wrote", config.RESULTS_DIR / "exp1_results.csv")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()