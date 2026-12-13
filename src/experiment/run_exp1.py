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
from src.metrics import build_topk_ground_truth
from src.utils import set_seed


def main() -> None:
    set_seed(config.RANDOM_SEED)
    _ratings, movies, bundle = load_or_preprocess()
    stats = save_split_stats(bundle)

    ground_truth = build_topk_ground_truth(bundle.test_warm)
    users_with_m = sum(1 for v in ground_truth.values() if len(v) >= config.GROUND_TRUTH_M)
    stats["topk_eval_users"] = len(ground_truth)
    stats["topk_users_with_M_or_more"] = users_with_m

    rows, timings = run_all_models(bundle.train, bundle.test_warm, movies)
    for row in rows:
        row["train_seconds"] = timings.get(row["method"].replace("_topk", ""), None)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    save_results_table(rows, config.RESULTS_DIR / "exp1_results.csv")
    md = format_markdown_table(df, "Exp1 — So sánh phương pháp (ratings_small)")
    md += "\n### Thời gian huấn luyện (giây)\n\n"
    md += json.dumps(timings, indent=2) + "\n\n"
    md += "### Chia dữ liệu / Top-K\n\n"
    md += json.dumps(stats, indent=2) + "\n"
    (config.RESULTS_DIR / "exp1_results.md").write_text(md, encoding="utf-8")
    with open(config.RESULTS_DIR / "exp1_timings.json", "w") as f:
        json.dump(timings, f, indent=2)

    print("Wrote", config.RESULTS_DIR / "exp1_results.csv")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()