"""EASE (Steck 2019), sparse Gram matrix, full item-kNN, filtered/blended SVD ranking."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from src.full.models import top_k_from_scores


def gram_sparse(X: csr_matrix, budget: float = 3e7, heavy_threshold: int = 2000, log=None) -> np.ndarray:
    """Dense float32 G = X^T X for a sparse users x items matrix, without materializing a dense X.

    Light users go through scipy sparse products in chunks whose sum(n_u^2) stays under `budget`
    (bounds the temporary sparse result); heavy users (> heavy_threshold items) are cheaper as dense
    BLAS blocks.
    """
    n_items = X.shape[1]
    G = np.zeros((n_items, n_items), dtype=np.float32)
    nnz = np.diff(X.indptr)
    heavy = np.flatnonzero(nnz > heavy_threshold)
    light = np.flatnonzero((nnz <= heavy_threshold) & (nnz > 0))
    for a in range(0, len(heavy), 500):
        blk = X[heavy[a : a + 500]].toarray()
        G += blk.T @ blk
        del blk
    if len(light):
        XL = X[light].tocsr()
        cost = np.cumsum(np.diff(XL.indptr).astype(np.float64) ** 2)
        start, n_chunks = 0, 0
        while start < XL.shape[0]:
            base = cost[start - 1] if start else 0.0
            end = int(np.searchsorted(cost, base + budget, side="right"))
            end = min(max(end, start + 1), XL.shape[0])
            blk = XL[start:end]
            S = (blk.T.tocsr() @ blk).tocoo()
            G[S.row, S.col] += S.data
            del S, blk
            start = end
            n_chunks += 1
        if log:
            log(f"    gram: {len(light):,} light users in {n_chunks} chunks, {len(heavy):,} heavy users dense")
    return G


class EASE:
    """Embarrassingly Shallow Autoencoder: B = I - P / diag(P), P = (X^T X + lambda I)^-1, diag(B) = 0."""

    def __init__(self, lam: float = 500.0):
        self.lam = lam

    def fit_gram(self, G: np.ndarray, copy: bool = True) -> "EASE":
        from scipy.linalg import inv

        A = G.copy() if copy else G
        A[np.diag_indices_from(A)] += np.float32(self.lam)
        # G is symmetric, so A.T (a Fortran-ordered view) lets LAPACK invert fully in place (no extra copy)
        P = inv(A.T, overwrite_a=True, check_finite=False)
        d = np.diag(P).copy()
        P /= -d[None, :]
        np.fill_diagonal(P, 0.0)
        self.B_ = P
        return self

    def recommend(self, rows: csr_matrix, k: int = 20, batch: int = 1000) -> np.ndarray:
        """rows: (n, n_items) binary matrix of the users' (fold-in / train) items."""
        out = np.full((rows.shape[0], k), -1, dtype=np.int32)
        for a in range(0, rows.shape[0], batch):
            blk = rows[a : a + batch]
            scores = blk.toarray().astype(np.float32) @ self.B_
            out[a : a + batch] = top_k_from_scores(scores, blk, k)
        return out


class ItemKNNGram:
    """Cosine item-item CF over ALL items (Gram-based), optional top-k neighbours per item."""

    def __init__(self, k_neighbors: int | None = None):
        self.k_neighbors = k_neighbors

    def fit_gram(self, G: np.ndarray, inplace: bool = False) -> "ItemKNNGram":
        norm = np.sqrt(np.diag(G)).astype(np.float32)
        norm[norm == 0] = 1.0
        S = G if inplace else G.copy()  # inplace=True destroys G (saves 1 GB)
        S /= norm[:, None]
        S /= norm[None, :]
        np.fill_diagonal(S, 0.0)
        k = self.k_neighbors
        if k and k < S.shape[1]:
            for a in range(0, S.shape[0], 1000):
                blk = S[a : a + 1000]
                drop = np.argpartition(-blk, k, axis=1)[:, k:]
                np.put_along_axis(blk, drop, 0.0, axis=1)
        self.sim_ = S
        return self

    def recommend(self, rows: csr_matrix, k: int = 20, batch: int = 1000) -> np.ndarray:
        out = np.full((rows.shape[0], k), -1, dtype=np.int32)
        for a in range(0, rows.shape[0], batch):
            blk = rows[a : a + batch]
            scores = blk.toarray().astype(np.float32) @ self.sim_
            out[a : a + batch] = top_k_from_scores(scores, blk, k, min_score=0.0)
        return out


def svd_filtered_score_fn(svd, item_count: np.ndarray, min_count: int, beta: float):
    """Scores for SVD ranking restricted to items with >= min_count train ratings and blended
    with beta * log(1 + count) (popularity prior)."""
    allowed = item_count >= min_count
    bonus = (beta * np.log1p(item_count)).astype(np.float32)

    def fn(users: np.ndarray) -> np.ndarray:
        s = svd.score_users(users)
        s += bonus[None, :]
        s[:, ~allowed] = -np.inf
        return s

    return fn
