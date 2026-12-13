"""Vectorized evaluation for the full dataset (same definitions as src/metrics.py)."""

from __future__ import annotations

import numpy as np

from src import config
from src.full.data import FullData


def rating_metrics(model_predict, data: FullData) -> dict[str, float]:
    """RMSE / MAE over the whole warm test set (chunked, float64 accumulation)."""
    se = ae = 0.0
    n = len(data.test_u)
    step = 2_000_000
    for a in range(0, n, step):
        u, i, r = data.test_u[a : a + step], data.test_i[a : a + step], data.test_r[a : a + step]
        err = model_predict(u, i).astype(np.float64) - r
        se += float(np.dot(err, err))
        ae += float(np.abs(err).sum())
    return {"RMSE": (se / n) ** 0.5, "MAE": ae / n, "n_test_rows": n}


def choose_eval_users(data: FullData, n_users: int, seed: int = config.RANDOM_SEED) -> np.ndarray:
    eligible = np.flatnonzero(np.diff(data.test_ptr) > 0)
    if len(eligible) > n_users:
        eligible = np.sort(np.random.default_rng(seed).choice(eligible, size=n_users, replace=False))
    return eligible.astype(np.int64)


def build_ground_truth(data: FullData, users: np.ndarray, m: int = config.GROUND_TRUTH_M) -> tuple[np.ndarray, np.ndarray]:
    """First M warm test items (chronological) per user; padded with -1."""
    gt = np.full((len(users), m), -1, dtype=np.int32)
    glen = np.zeros(len(users), dtype=np.int64)
    for n, uu in enumerate(users):
        items = data.test_i[data.test_ptr[uu] : data.test_ptr[uu + 1]][:m]
        gt[n, : len(items)] = items
        glen[n] = len(items)
    return gt, glen


def topk_metrics(rec: np.ndarray, gt: np.ndarray, glen: np.ndarray, ks=config.TOP_K_LIST) -> dict[str, float]:
    """Precision/Recall/NDCG@K averaged over users (rec padded with -1 = no recommendation)."""
    hits = (rec[:, :, None] == gt[:, None, :]).any(axis=2) & (rec >= 0)
    max_k = rec.shape[1]
    disc = 1.0 / np.log2(np.arange(max_k) + 2)
    ideal_cum = np.cumsum(disc)
    out: dict[str, float] = {}
    for k in ks:
        h = hits[:, :k].astype(np.float64)
        nh = h.sum(axis=1)
        dcg = (h * disc[:k]).sum(axis=1)
        idcg = ideal_cum[np.minimum(glen, k) - 1]
        out[f"Precision@{k}"] = float((nh / k).mean())
        out[f"Recall@{k}"] = float((nh / glen).mean())
        out[f"NDCG@{k}"] = float((dcg / idcg).mean())
    out["n_users_eval"] = float(len(rec))
    out["frac_users_with_recs"] = float((rec[:, 0] >= 0).mean())
    return out
