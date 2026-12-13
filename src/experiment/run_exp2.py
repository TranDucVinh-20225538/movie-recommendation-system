from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.experiment.common import (
    format_markdown_table,
    load_or_preprocess,
    rating_metrics_on_test,
    topk_metrics_on_test,
    save_results_table,
)
from src.models.als import ImplicitALS
from src.models.baselines import BiasedBaseline, MostPopularRecommender
from src.models.svd import MatrixFactorizationSVD
from src.split import subsample_train_chronological
from src.utils import set_seed

# Representative subset for Exp2 (training time vs data size)
EXP2_METHODS_RATING = ("UserItemBias", "SVD")
EXP2_METHODS_TOPK = ("Popular", "ALS")


def main() -> None:
    set_seed(config.RANDOM_SEED)
    _ratings, movies, bundle = load_or_preprocess()
    rows = []

    for frac in config.EXP2_TRAIN_FRACTIONS:
        train_sub = subsample_train_chronological(bundle.train, frac)
        n_rows = len(train_sub)

        t0 = time.perf_counter()
        bb = BiasedBaseline().fit(train_sub)
        t_bb = time.perf_counter() - t0
        m_bb = rating_metrics_on_test(bb, bundle.test_warm)
        rows.append(
            {
                "train_fraction": frac,
                "train_rows": n_rows,
                "method": "UserItemBias",
                "task": "rating",
                "train_seconds": t_bb,
                **m_bb,
            }
        )

        t0 = time.perf_counter()
        svd = MatrixFactorizationSVD(n_factors=config.SVD_LATENT_DIM).fit(train_sub)
        t_svd = time.perf_counter() - t0
        m_svd = rating_metrics_on_test(svd, bundle.test_warm)
        rows.append(
            {
                "train_fraction": frac,
                "train_rows": n_rows,
                "method": "SVD",
                "task": "rating",
                "train_seconds": t_svd,
                **m_svd,
            }
        )

        t0 = time.perf_counter()
        pop = MostPopularRecommender().fit(train_sub)
        t_pop = time.perf_counter() - t0
        m_pop = topk_metrics_on_test(pop, train_sub, bundle.test_warm)
        rows.append(
            {
                "train_fraction": frac,
                "train_rows": n_rows,
                "method": "Popular",
                "task": "topk",
                "train_seconds": t_pop,
                **m_pop,
            }
        )

        t0 = time.perf_counter()
        als = ImplicitALS(n_factors=config.ALS_LATENT_DIM).fit(train_sub)
        t_als = time.perf_counter() - t0
        m_als = topk_metrics_on_test(als, train_sub, bundle.test_warm)
        rows.append(
            {
                "train_fraction": frac,
                "train_rows": n_rows,
                "method": "ALS",
                "task": "topk",
                "train_seconds": t_als,
                **m_als,
            }
        )

    df = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_results_table(rows, config.RESULTS_DIR / "exp2_results.csv")
    (config.RESULTS_DIR / "exp2_results.md").write_text(
        format_markdown_table(df, "Exp2 — Ảnh hưởng kích thước tập train"),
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
        ax.set_xlabel("Train fraction")
        ax.legend()
        ax.grid(True, alpha=0.3)

    for method, ax in [("ALS", axes[1, 0]), ("Popular", axes[1, 1])]:
        sub = df[(df["method"] == method) & (df["task"] == "topk")].sort_values("train_fraction")
        ax.plot(sub["train_fraction"], sub["NDCG@10"], marker="o", label="NDCG@10")
        ax.plot(sub["train_fraction"], sub["Precision@10"], marker="s", label="Precision@10")
        ax.set_title(f"{method} — Top-K")
        ax.set_xlabel("Train fraction")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = config.RESULTS_DIR / "exp2_plots.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    for method in ("SVD", "ALS", "UserItemBias", "Popular"):
        sub = df[df["method"] == method].sort_values("train_fraction")
        ax2.plot(sub["train_fraction"], sub["train_seconds"], marker="o", label=method)
    ax2.set_xlabel("Train fraction")
    ax2.set_ylabel("Train time (s)")
    ax2.set_title("Exp2 — Training time vs data size")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(config.RESULTS_DIR / "exp2_training_time.png", dpi=120)
    plt.close(fig2)


if __name__ == "__main__":
    main()