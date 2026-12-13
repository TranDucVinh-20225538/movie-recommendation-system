from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd

from src import config


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def build_topk_ground_truth(
    test_warm: pd.DataFrame,
    m: int = config.GROUND_TRUTH_M,
) -> dict[int, list[int]]:
    """
  For each user, ground truth = chronologically first M movieIds in warm test.
    """
    gt: dict[int, list[int]] = {}
    for uid, grp in test_warm.groupby("userId"):
        ordered = grp.sort_values("timestamp")["movieId"].tolist()
        gt[int(uid)] = ordered[:m]
    return gt


def precision_recall_ndcg_at_k(
    recommended: list[int],
    relevant: set[int],
    k: int,
) -> tuple[float, float, float]:
    rec_k = recommended[:k]
    if not rec_k:
        return 0.0, 0.0, 0.0
    hits = [1 if item in relevant else 0 for item in rec_k]
    precision = sum(hits) / k
    recall = sum(hits) / len(relevant) if relevant else 0.0
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    ideal_hits = sorted(hits, reverse=True)
    idcg = sum(h / math.log2(i + 2) for i, h in enumerate(ideal_hits))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return precision, recall, ndcg


def evaluate_topk(
    recommendations: dict[int, list[int]],
    ground_truth: dict[int, list[int]],
    ks: tuple[int, ...] = config.TOP_K_LIST,
    min_relevant: int = 1,
) -> dict[str, float]:
    """Average Precision@K, Recall@K, NDCG@K over users with ground truth."""
    sums: dict[str, float] = defaultdict(float)
    counts = 0
    for uid, rel_list in ground_truth.items():
        if len(rel_list) < min_relevant:
            continue
        if uid not in recommendations:
            continue
        rel = set(rel_list)
        rec = recommendations[uid]
        for k in ks:
            p, r, n = precision_recall_ndcg_at_k(rec, rel, k)
            sums[f"Precision@{k}"] += p
            sums[f"Recall@{k}"] += r
            sums[f"NDCG@{k}"] += n
        counts += 1
    if counts == 0:
        return {key: float("nan") for key in sums} or {
            f"Precision@{k}": float("nan") for k in ks
        }
    return {key: val / counts for key, val in sums.items()}


def evaluate_rating_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    return {"RMSE": rmse(y_true, y_pred), "MAE": mae(y_true, y_pred)}