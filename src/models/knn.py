from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.matrices import build_rating_matrix


def _cosine_similarity_sparse(mat: csr_matrix) -> np.ndarray:
    """Row-wise cosine similarity for sparse matrix (dense output)."""
    normed = mat.copy().astype(np.float64)
    norms = np.sqrt(normed.multiply(normed).sum(axis=1)).A1
    norms[norms == 0] = 1.0
    inv = 1.0 / norms
    normed = csr_matrix(
        (normed.data * inv[normed.nonzero()[0]], normed.nonzero()),
        shape=normed.shape,
    )
    sim = (normed @ normed.T).toarray()
    np.fill_diagonal(sim, 0.0)
    return sim


class UserKNN:
    def __init__(self, k_neighbors: int = 40, min_common: int = 1):
        self.k_neighbors = k_neighbors
        self.min_common = min_common
        self.rm_: object = None
        self.user_sim_: np.ndarray | None = None

    def fit(self, ratings: pd.DataFrame) -> "UserKNN":
        self.rm_ = build_rating_matrix(ratings)
        self.user_sim_ = _cosine_similarity_sparse(self.rm_.matrix)
        return self

    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        assert self.rm_ is not None and self.user_sim_ is not None
        preds = []
        mat = self.rm_.matrix
        for u, m in zip(user_ids, item_ids):
            ui = self.rm_.user_index.get(int(u))
            mi = self.rm_.item_index.get(int(m))
            if ui is None or mi is None:
                preds.append(self.rm_.global_mean)
                continue
            sims = self.user_sim_[ui]
            rated = mat[:, mi].nonzero()[0]
            if len(rated) == 0:
                preds.append(self.rm_.user_means[ui])
                continue
            pairs = [(sims[j], mat[j, mi]) for j in rated if sims[j] > 0]
            pairs.sort(key=lambda x: x[0], reverse=True)
            pairs = pairs[: self.k_neighbors]
            if not pairs:
                preds.append(self.rm_.user_means[ui])
                continue
            num = sum(s * r for s, r in pairs)
            den = sum(abs(s) for s, _ in pairs)
            preds.append(float(num / den) if den else self.rm_.user_means[ui])
        return np.array(preds, dtype=float)

    def recommend(
        self,
        user_id: int,
        seen_items: set[int],
        k: int = 20,
        candidate_items: set[int] | None = None,
    ) -> list[int]:
        assert self.rm_ is not None and self.user_sim_ is not None
        ui = self.rm_.user_index.get(int(user_id))
        if ui is None:
            return []
        sims = self.user_sim_[ui]
        neighbors = np.argsort(-sims)[: self.k_neighbors]
        scores: dict[int, float] = {}
        mat = self.rm_.matrix
        for nj in neighbors:
            w = sims[nj]
            if w <= 0:
                continue
            row = mat[nj]
            for mi, rating in zip(row.indices, row.data):
                item = int(self.rm_.item_ids[mi])
                if item in seen_items:
                    continue
                if candidate_items is not None and item not in candidate_items:
                    continue
                scores[item] = scores.get(item, 0.0) + w * rating
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [item for item, _ in ranked[:k]]


class ItemKNN:
    def __init__(self, k_neighbors: int = 40):
        self.k_neighbors = k_neighbors
        self.rm_: object = None
        self.item_sim_: np.ndarray | None = None

    def fit(self, ratings: pd.DataFrame) -> "ItemKNN":
        self.rm_ = build_rating_matrix(ratings)
        self.item_sim_ = _cosine_similarity_sparse(self.rm_.matrix.T)
        return self

    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        assert self.rm_ is not None and self.item_sim_ is not None
        preds = []
        mat = self.rm_.matrix
        for u, m in zip(user_ids, item_ids):
            ui = self.rm_.user_index.get(int(u))
            mi = self.rm_.item_index.get(int(m))
            if ui is None or mi is None:
                preds.append(self.rm_.global_mean)
                continue
            user_row = mat[ui]
            sims = self.item_sim_[mi]
            num = den = 0.0
            pairs = []
            for mj, rating in zip(user_row.indices, user_row.data):
                s = sims[mj]
                if s > 0:
                    pairs.append((s, rating))
            pairs.sort(key=lambda x: x[0], reverse=True)
            for s, r in pairs[: self.k_neighbors]:
                num += s * r
                den += abs(s)
            preds.append(float(num / den) if den else self.rm_.user_means[ui])
        return np.array(preds, dtype=float)

    def recommend(
        self,
        user_id: int,
        seen_items: set[int],
        k: int = 20,
        candidate_items: set[int] | None = None,
    ) -> list[int]:
        assert self.rm_ is not None and self.item_sim_ is not None
        ui = self.rm_.user_index.get(int(user_id))
        if ui is None:
            return []
        mat = self.rm_.matrix
        user_row = mat[ui]
        scores: dict[int, float] = {}
        for mi_seed, rating in zip(user_row.indices, user_row.data):
            sims = self.item_sim_[mi_seed]
            top = np.argsort(-sims)[: self.k_neighbors]
            for mj in top:
                s = sims[mj]
                if s <= 0:
                    continue
                item = int(self.rm_.item_ids[mj])
                if item in seen_items:
                    continue
                if candidate_items is not None and item not in candidate_items:
                    continue
                scores[item] = scores.get(item, 0.0) + s * rating
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [item for item, _ in ranked[:k]]