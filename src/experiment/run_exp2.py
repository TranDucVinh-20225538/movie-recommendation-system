from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.experiment.common import (
    format_markdown_table,
    load_or_preprocess,
    rating_metrics_on_test,
    run_all_models,
    save_results_table,
    topk_metrics_on_test,
)
from src.models.als import ImplicitALS
from src.models.baselines import BiasedBaseline, MostPopularRecommender
from src.models.content import ContentBasedRecommender
from src.models.knn import UserKNN
from src.models.ncf import NCFRecommender
from src.models.svd import MatrixFactorizationSVD
from src.experiment.tune import apply_tuned_params, tune_hyperparameters
from src.split import subsample_train_per_user
from src.utils import set_seed


def _row_metrics(row: dict, metrics: dict) -> None:
    for k, v in metrics.items():
        row[k] = v


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Exp2: ratings_small (default) or the FULL ratings.csv")
    ap.add_argument("--dataset", choices=("small", "full"), default="small")
    args, rest = ap.parse_known_args(argv)
    if args.dataset == "full":
        # full mode: results go to results/full/ ; extra flags are passed to src.full.run_full
        from src.full.run_full import main as full_main

        full_main(["--exp", "2", *rest])
        return
    set_seed(config.RANDOM_SEED)
    _ratings, movies, bundle = load_or_preprocess(with_val=True)
    tuned = tune_hyperparameters(bundle)
    apply_tuned_params(tuned)

    rows: list[dict] = []

    for frac in config.EXP2_TRAIN_FRACTIONS:
        train_sub = subsample_train_per_user(bundle.train, frac)
        n_rows = len(train_sub)

        t0_models = [
            ("UserItemBias", "rating", lambda: BiasedBaseline().fit(train_sub)),
            ("SVD", "rating", lambda: MatrixFactorizationSVD(n_factors=config.SVD_LATENT_DIM).fit(train_sub)),
            (
                "NCF",
                "rating",
                lambda: NCFRecommender(
                    task="rating",
                    n_epochs=config.NCF_RATING_EPOCHS,
                    reg=config.NCF_RATING_REG,
                    batch_size=1024,
                ).fit(train_sub),
            ),
            ("Popular", "topk", lambda: MostPopularRecommender().fit(train_sub)),
            (
                "ALS",
                "topk",
                lambda: ImplicitALS(
                    n_factors=config.ALS_LATENT_DIM,
                    alpha=config.ALS_ALPHA,
                    iterations=config.ALS_ITERATIONS,
                ).fit(train_sub),
            ),
            ("UserKNN_topk", "topk", lambda: UserKNN(k_neighbors=config.KNN_NEIGHBORS).fit(train_sub)),
            ("ContentTFIDF", "topk", lambda: ContentBasedRecommender().fit(movies, train_sub)),
            (
                "NCF_topk",
                "topk",
                lambda: NCFRecommender(
                    task="topk",
                    n_epochs=config.NCF_EPOCHS,
                    num_negatives=config.NCF_NEGATIVES,
                ).fit(train_sub),
            ),
        ]

        import time

        for method, task, fit_fn in t0_models:
            t0 = time.perf_counter()
            model = fit_fn()
            train_sec = time.perf_counter() - t0
            row = {
                "train_fraction": frac,
                "train_rows": n_rows,
                "method": method,
                "task": task,
                "train_seconds": train_sec,
            }
            if task == "rating":
                _row_metrics(row, rating_metrics_on_test(model, bundle.test_warm))
            else:
                _row_metrics(row, topk_metrics_on_test(model, train_sub, bundle.test_warm))
            rows.append(row)

    df = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_results_table(rows, config.RESULTS_DIR / "exp2_results.csv")
    (config.RESULTS_DIR / "exp2_results.md").write_text(
        format_markdown_table(df, "Exp2 — train size (per-user subsample)"),
        encoding="utf-8",
    )
    plot_exp2(df)
    print("Wrote", config.RESULTS_DIR / "exp2_results.csv")


def plot_exp2(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    for method, ax in [("SVD", axes[0, 0]), ("UserItemBias", axes[0, 1])]:
        sub = df[(df["method"] == method) & (df["task"] == "rating")].sort_values("train_fraction")
        ax.plot(sub["train_fraction"], sub["RMSE"], marker="o", label="RMSE")
        ax.plot(sub["train_fraction"], sub["MAE"], marker="s", label="MAE")
        ax.set_title(f"{method} — rating")
        ax.set_xlabel("Train fraction (per user)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    for method, ax in [("ALS", axes[1, 0]), ("UserKNN_topk", axes[1, 1])]:
        sub = df[(df["method"] == method) & (df["task"] == "topk")].sort_values("train_fraction")
        ylab = "NDCG@10"
        ax.plot(sub["train_fraction"], sub[ylab], marker="o", label=ylab)
        ax.plot(sub["train_fraction"], sub["Precision@10"], marker="s", label="P@10")
        pop = df[(df["method"] == "Popular") & (df["task"] == "topk")].sort_values("train_fraction")
        ax.plot(pop["train_fraction"], pop["NDCG@10"], marker="x", linestyle="--", label="Popular NDCG@10")
        ax.set_title(f"{method} vs Popular — Top-K")
        ax.set_xlabel("Train fraction (per user)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "exp2_plots.png", dpi=120)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    for method in df["method"].unique():
        sub = df[df["method"] == method].sort_values("train_fraction")
        ax2.plot(sub["train_fraction"], sub["train_seconds"], marker="o", label=method)
    ax2.set_xlabel("Train fraction (per user)")
    ax2.set_ylabel("Train time (s)")
    ax2.set_title("Exp2 — training time")
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(config.RESULTS_DIR / "exp2_training_time.png", dpi=120)
    plt.close(fig2)


if __name__ == "__main__":
    main()