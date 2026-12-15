from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.metrics import (
    build_topk_ground_truth,
    evaluate_rating_predictions,
    evaluate_topk_both_modes,
)
from src.models.als import ImplicitALS
from src.models.baselines import BiasedBaseline, GlobalMeanBaseline, MostPopularRecommender
from src.models.content import ContentBasedRecommender
from src.models.knn import ItemKNN, UserKNN
from src.models.ncf import NCFRecommender
from src.models.svd import MatrixFactorizationSVD
from src.split import SplitBundle, subsample_train_per_user
from src.utils import set_seed


def user_seen_items(train: pd.DataFrame) -> dict[int, set[int]]:
    seen: dict[int, set[int]] = {}
    for uid, grp in train.groupby("userId"):
        seen[int(uid)] = set(grp["movieId"].astype(int).tolist())
    return seen


def rating_metrics_on_test(
    model,
    test_warm: pd.DataFrame,
) -> dict[str, float]:
    users = test_warm["userId"].to_numpy()
    items = test_warm["movieId"].to_numpy()
    y_true = test_warm["rating"].to_numpy(dtype=float)
    y_pred = model.predict(users, items)
    return evaluate_rating_predictions(y_true, y_pred)


def topk_metrics_on_test(
    model,
    train: pd.DataFrame,
    test_warm: pd.DataFrame,
    max_k: int = config.RECOMMEND_MAX_K,
) -> dict[str, float]:
    seen = user_seen_items(train)
    ground_truth = build_topk_ground_truth(test_warm, mode="chronological")
    recs: dict[int, list[int]] = {}
    for uid in ground_truth:
        if uid not in seen:
            continue
        recs[uid] = model.recommend(uid, seen[uid], k=max_k)
    return evaluate_topk_both_modes(recs, test_warm)


def run_all_models(
    train: pd.DataFrame,
    test_warm: pd.DataFrame,
    movies: pd.DataFrame,
    knn_k: int | None = None,
    svd_dim: int | None = None,
    als_dim: int | None = None,
) -> tuple[list[dict], dict]:
    set_seed(config.RANDOM_SEED)
    knn_k = knn_k or config.KNN_NEIGHBORS
    svd_dim = svd_dim or config.SVD_LATENT_DIM
    als_dim = als_dim or config.ALS_LATENT_DIM

    results: list[dict] = []
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    gm = GlobalMeanBaseline().fit(train)
    timings["GlobalMean"] = time.perf_counter() - t0
    row = {"method": "GlobalMean", "type": "rating"}
    row.update(rating_metrics_on_test(gm, test_warm))
    results.append(row)

    t0 = time.perf_counter()
    bb = BiasedBaseline().fit(train)
    timings["UserItemBias"] = time.perf_counter() - t0
    row = {"method": "UserItemBias", "type": "rating"}
    row.update(rating_metrics_on_test(bb, test_warm))
    results.append(row)

    t0 = time.perf_counter()
    uknn = UserKNN(k_neighbors=knn_k).fit(train)
    timings["UserKNN"] = time.perf_counter() - t0
    row = {"method": "UserKNN", "type": "rating"}
    row.update(rating_metrics_on_test(uknn, test_warm))
    results.append(row)

    t0 = time.perf_counter()
    iknn = ItemKNN(k_neighbors=knn_k).fit(train)
    timings["ItemKNN"] = time.perf_counter() - t0
    row = {"method": "ItemKNN", "type": "rating"}
    row.update(rating_metrics_on_test(iknn, test_warm))
    results.append(row)

    t0 = time.perf_counter()
    svd = MatrixFactorizationSVD(n_factors=svd_dim).fit(train)
    timings["SVD"] = time.perf_counter() - t0
    row = {"method": "SVD", "type": "rating"}
    row.update(rating_metrics_on_test(svd, test_warm))
    results.append(row)

    t0 = time.perf_counter()
    ncf_rating = NCFRecommender(
        task="rating",
        n_epochs=config.NCF_RATING_EPOCHS,
        reg=config.NCF_RATING_REG,
        batch_size=1024,
    ).fit(train)
    timings["NCF"] = time.perf_counter() - t0
    row = {"method": "NCF", "type": "rating"}
    row.update(rating_metrics_on_test(ncf_rating, test_warm))
    results.append(row)

    t0 = time.perf_counter()
    pop = MostPopularRecommender().fit(train)
    timings["Popular"] = time.perf_counter() - t0
    row = {"method": "Popular", "type": "topk"}
    row.update(topk_metrics_on_test(pop, train, test_warm))
    results.append(row)

    t0 = time.perf_counter()
    als = ImplicitALS(
        n_factors=als_dim,
        alpha=config.ALS_ALPHA,
        iterations=config.ALS_ITERATIONS,
        reg=config.ALS_REG,
    ).fit(train)
    timings["ALS"] = time.perf_counter() - t0
    row = {"method": "ALS", "type": "topk"}
    row.update(topk_metrics_on_test(als, train, test_warm))
    results.append(row)

    t0 = time.perf_counter()
    cb = ContentBasedRecommender().fit(movies, train)
    timings["ContentTFIDF"] = time.perf_counter() - t0
    row = {"method": "ContentTFIDF", "type": "topk"}
    row.update(topk_metrics_on_test(cb, train, test_warm))
    results.append(row)

    t0 = time.perf_counter()
    ncf_topk = NCFRecommender(
        task="topk",
        n_epochs=config.NCF_EPOCHS,
        num_negatives=config.NCF_NEGATIVES,
    ).fit(train)
    timings["NCF_topk"] = time.perf_counter() - t0
    row = {"method": "NCF_topk", "type": "topk"}
    row.update(topk_metrics_on_test(ncf_topk, train, test_warm))
    results.append(row)

    for name, model in [
        ("UserKNN_topk", uknn),
        ("ItemKNN_topk", iknn),
        ("SVD_topk", svd),
    ]:
        row = {"method": name, "type": "topk"}
        row.update(topk_metrics_on_test(model, train, test_warm))
        results.append(row)

    return results, timings


def save_results_table(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def format_markdown_table(df: pd.DataFrame, title: str) -> str:
    cols = df.columns.tolist()
    lines = [f"## {title}", ""]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, float):
                cells.append(f"{val:.4f}" if not np.isnan(val) else "")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def load_or_preprocess(with_val: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, SplitBundle]:
    from src.data.preprocess import run_preprocess
    from src.split import make_splits

    if (config.DATA_PROCESSED / "ratings_clean.csv").exists():
        ratings = pd.read_csv(config.DATA_PROCESSED / "ratings_clean.csv")
        movies = pd.read_csv(config.DATA_PROCESSED / "movies_content.csv")
    else:
        out = run_preprocess(save=True)
        ratings = out["ratings"]
        movies = out["movies"]

    bundle = make_splits(ratings, with_val=with_val)
    return ratings, movies, bundle


def save_split_stats(bundle: SplitBundle) -> dict:
    gt_users = build_topk_ground_truth(bundle.test_warm, mode="chronological")
    stats = {
        **bundle.test_drop_stats,
        "train_rows": len(bundle.train),
        "train_users": bundle.train["userId"].nunique(),
        "train_items": bundle.train["movieId"].nunique(),
        "topk_eval_users_chronological": len(gt_users),
        "topk_avg_gt_size": float(np.mean([len(v) for v in gt_users.values()])) if gt_users else 0.0,
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "split_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    return stats