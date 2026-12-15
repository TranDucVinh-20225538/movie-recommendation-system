from __future__ import annotations

import json
from pathlib import Path

from src import config
from src.experiment.common import topk_metrics_on_test, user_seen_items
from src.metrics import build_topk_ground_truth, evaluate_topk
from src.models.als import ImplicitALS
from src.models.knn import ItemKNN, UserKNN
from src.models.ncf import NCFRecommender
from src.models.svd import MatrixFactorizationSVD
from src.split import SplitBundle
from src.utils import set_seed


def _val_frames(bundle: SplitBundle):
    for uid, (tr, va) in bundle.val_users.items():
        if len(va) == 0:
            continue
        yield int(uid), tr, va


def _merge_val_train(bundle: SplitBundle):
    """Per-user: pseudo-train = val_train_part, eval = val_holdout (warm items only)."""
    pairs = list(_val_frames(bundle))
    if not pairs:
        return None, None
    import pandas as pd

    train_rows = [tr for _, tr, _ in pairs]
    val_rows = [va for _, _, va in pairs]
    val_train = pd.concat(train_rows, ignore_index=True)
    val_test = pd.concat(val_rows, ignore_index=True)
    train_items = set(val_train["movieId"].unique())
    val_warm = val_test[val_test["movieId"].isin(train_items)]
    return val_train, val_warm


def tune_hyperparameters(bundle: SplitBundle) -> dict:
    set_seed(config.RANDOM_SEED)
    val_train, val_warm = _merge_val_train(bundle)
    if val_train is None or len(val_warm) == 0:
        return {
            "KNN_NEIGHBORS": config.KNN_NEIGHBORS,
            "SVD_LATENT_DIM": config.SVD_LATENT_DIM,
            "ALS_LATENT_DIM": config.ALS_LATENT_DIM,
            "ALS_ALPHA": config.ALS_ALPHA,
            "ALS_ITERATIONS": config.ALS_ITERATIONS,
            "NCF_NEGATIVES": config.NCF_NEGATIVES,
            "NCF_EPOCHS": config.NCF_EPOCHS,
            "note": "validation empty; using defaults",
        }

    seen = user_seen_items(val_train)
    gt = build_topk_ground_truth(val_warm, mode="chronological")

    best_knn_k = config.KNN_NEIGHBORS
    best_knn_ndcg = -1.0
    for k in (30, 50, 70):
        uk = UserKNN(k_neighbors=k).fit(val_train)
        recs = {u: uk.recommend(u, seen[u], k=config.RECOMMEND_MAX_K) for u in gt if u in seen}
        ndcg = evaluate_topk(recs, gt).get("NDCG@10", 0.0)
        if ndcg > best_knn_ndcg:
            best_knn_ndcg = ndcg
            best_knn_k = k

    best_svd_dim = config.SVD_LATENT_DIM
    best_svd_ndcg = -1.0
    for dim in (32, 50, 64):
        svd = MatrixFactorizationSVD(n_factors=dim, n_epochs=20).fit(val_train)
        recs = {u: svd.recommend(u, seen[u], k=config.RECOMMEND_MAX_K) for u in gt if u in seen}
        ndcg = evaluate_topk(recs, gt).get("NDCG@10", 0.0)
        if ndcg > best_svd_ndcg:
            best_svd_ndcg = ndcg
            best_svd_dim = dim

    best_als = (config.ALS_LATENT_DIM, config.ALS_ALPHA, config.ALS_ITERATIONS)
    best_als_ndcg = -1.0
    for dim in (32, 64):
        for alpha in (12.0, 24.0, 40.0):
            als = ImplicitALS(n_factors=dim, alpha=alpha, iterations=15).fit(val_train)
            recs = {u: als.recommend(u, seen[u], k=config.RECOMMEND_MAX_K) for u in gt if u in seen}
            ndcg = evaluate_topk(recs, gt).get("NDCG@10", 0.0)
            if ndcg > best_als_ndcg:
                best_als_ndcg = ndcg
                best_als = (dim, alpha, 20)

    best_ncf = (config.NCF_NEGATIVES, config.NCF_EPOCHS)
    best_ncf_ndcg = -1.0
    for neg in (4, 8):
        for ep in (6, 8, 12):
            ncf = NCFRecommender(task="topk", num_negatives=neg, n_epochs=ep).fit(val_train)
            recs = {u: ncf.recommend(u, seen[u], k=config.RECOMMEND_MAX_K) for u in gt if u in seen}
            ndcg = evaluate_topk(recs, gt).get("NDCG@10", 0.0)
            if ndcg > best_ncf_ndcg:
                best_ncf_ndcg = ndcg
                best_ncf = (neg, ep)

    tuned = {
        "KNN_NEIGHBORS": best_knn_k,
        "SVD_LATENT_DIM": best_svd_dim,
        "ALS_LATENT_DIM": best_als[0],
        "ALS_ALPHA": best_als[1],
        "ALS_ITERATIONS": best_als[2],
        "NCF_NEGATIVES": best_ncf[0],
        "NCF_EPOCHS": best_ncf[1],
        "val_ndcg@10": {
            "UserKNN": best_knn_ndcg,
            "SVD": best_svd_ndcg,
            "ALS": best_als_ndcg,
            "NCF_topk": best_ncf_ndcg,
        },
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "tuned_params.json", "w") as f:
        json.dump(tuned, f, indent=2)
    return tuned


def apply_tuned_params(tuned: dict) -> None:
    config.KNN_NEIGHBORS = int(tuned["KNN_NEIGHBORS"])
    config.SVD_LATENT_DIM = int(tuned["SVD_LATENT_DIM"])
    config.ALS_LATENT_DIM = int(tuned["ALS_LATENT_DIM"])
    config.ALS_ALPHA = float(tuned["ALS_ALPHA"])
    config.ALS_ITERATIONS = int(tuned.get("ALS_ITERATIONS", config.ALS_ITERATIONS))
    config.NCF_NEGATIVES = int(tuned.get("NCF_NEGATIVES", config.NCF_NEGATIVES))
    config.NCF_EPOCHS = int(tuned.get("NCF_EPOCHS", config.NCF_EPOCHS))