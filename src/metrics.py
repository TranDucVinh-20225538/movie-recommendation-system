from __future__ import annotations

import math
from collections import defaultdict
from typing import Literal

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
    mode: Literal["chronological", "high_rating"] = "chronological",
    rating_threshold: float = config.HIGH_RATING_THRESHOLD,
) -> dict[int, list[int]]:
    """
    Ground truth per user:
    - chronological: first M test movies by time (or all if fewer)
    - high_rating: test movies with rating >= threshold, chronological, capped at M
    """
    gt: dict[int, list[int]] = {}
    for uid, grp in test_warm.groupby("userId"):
        grp = grp.sort_values("timestamp")
        if mode == "high_rating":
            grp = grp[grp["rating"] >= rating_threshold]
        movies = grp["movieId"].astype(int).tolist()
        gt[int(uid)] = movies[:m] if m else movies
    return {u: items for u, items in gt.items() if items}


def precision_recall_ndcg_at_k(
    recommended: list[int],
    relevant: set[int],
    k: int,
) -> tuple[float, float, float]:
    rec_k = recommended[:k]
    if not rec_k or not relevant:
        return 0.0, 0.0, 0.0
    hits = [1 if item in relevant else 0 for item in rec_k]
    precision = sum(hits) / k
    recall = sum(hits) / len(relevant)
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    ideal_len = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_len))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return precision, recall, ndcg


def evaluate_topk(
    recommendations: dict[int, list[int]],
    ground_truth: dict[int, list[int]],
    ks: tuple[int, ...] = config.TOP_K_LIST,
    metric_suffix: str = "",
) -> dict[str, float]:
    """Average Precision@K, Recall@K, NDCG@K over users present in ground_truth."""
    sums: dict[str, float] = defaultdict(float)
    counts = 0
    for uid, rel_list in ground_truth.items():
        if uid not in recommendations:
            continue
        rel = set(rel_list)
        rec = recommendations[uid]
        for k in ks:
            p, r, n = precision_recall_ndcg_at_k(rec, rel, k)
            sfx = metric_suffix
            sums[f"Precision@{k}{sfx}"] += p
            sums[f"Recall@{k}{sfx}"] += r
            sums[f"NDCG@{k}{sfx}"] += n
        counts += 1
    out: dict[str, float] = {}
    if counts == 0:
        for k in ks:
            out[f"Precision@{k}{metric_suffix}"] = float("nan")
            out[f"Recall@{k}{metric_suffix}"] = float("nan")
            out[f"NDCG@{k}{metric_suffix}"] = float("nan")
        out[f"n_users{metric_suffix or '_eval'}"] = 0.0
        return out
    for key, val in sums.items():
        out[key] = val / counts
    out[f"n_users{metric_suffix or '_eval'}"] = float(counts)
    return out


def evaluate_topk_both_modes(
    recommendations: dict[int, list[int]],
    test_warm: pd.DataFrame,
) -> dict[str, float]:
    chron = build_topk_ground_truth(test_warm, mode="chronological")
    high = build_topk_ground_truth(test_warm, mode="high_rating")
    m1 = evaluate_topk(recommendations, chron, metric_suffix="")
    m2 = evaluate_topk(recommendations, high, metric_suffix="_rel4")
    return {**m1, **m2}


def evaluate_rating_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    return {"RMSE": rmse(y_true, y_pred), "MAE": mae(y_true, y_pred)}