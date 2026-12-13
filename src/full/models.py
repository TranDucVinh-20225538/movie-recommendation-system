"""Vectorized models for the full dataset (all operate on flat int32/float32 arrays).

UserItemBias, Popular, ALS (implicit), biased-MF "SVD" (numba SGD), restricted item-kNN (dense
chunked cosine on the most popular items), content TF-IDF (sparse profiles).
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix

from src import config


# --------------------------------------------------------------------------- baselines
class GlobalMean:
    def fit(self, r: np.ndarray) -> "GlobalMean":
        self.mu_ = float(r.mean())
        return self

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        return np.full(len(u), self.mu_, dtype=np.float32)


class UserItemBias:
    """Same shrunk-bias formula as src.models.baselines.BiasedBaseline, vectorized."""

    def __init__(self, reg: float = 5.0):
        self.reg = reg

    def fit(self, u, i, r, n_users, n_items) -> "UserItemBias":
        self.mu_ = float(r.mean(dtype=np.float64))
        nu = np.bincount(u, minlength=n_users).astype(np.float64)
        ni = np.bincount(i, minlength=n_items).astype(np.float64)
        su = np.bincount(u, weights=r, minlength=n_users)
        si = np.bincount(i, weights=r, minlength=n_items)
        with np.errstate(invalid="ignore", divide="ignore"):
            bu = np.where(nu > 0, su / np.maximum(nu, 1) - self.mu_, 0.0)
            bi = np.where(ni > 0, si / np.maximum(ni, 1) - self.mu_, 0.0)
        self.bu_ = (bu * nu / (nu + self.reg)).astype(np.float32)
        self.bi_ = (bi * ni / (ni + self.reg)).astype(np.float32)
        return self

    def predict(self, u, i) -> np.ndarray:
        return (self.mu_ + self.bu_[u] + self.bi_[i]).astype(np.float32)


class Popular:
    def fit(self, i: np.ndarray, n_items: int) -> "Popular":
        counts = np.bincount(i, minlength=n_items)
        self.order_ = np.argsort(-counts, kind="stable").astype(np.int32)
        self.counts_ = counts
        return self

    def recommend(self, users: np.ndarray, train: csr_matrix, k: int = 20) -> np.ndarray:
        out = np.full((len(users), k), -1, dtype=np.int32)
        for n, uu in enumerate(users):
            seen = train.indices[train.indptr[uu] : train.indptr[uu + 1]]
            cand = self.order_[: k + len(seen)]
            cand = cand[~np.isin(cand, seen, assume_unique=False)][:k]
            out[n, : len(cand)] = cand
        return out


# --------------------------------------------------------------------------- biased MF ("SVD")
@njit(cache=True, fastmath=True)
def _sgd_epoch(u, i, r, perm, U, V, bu, bi, mu, lr, reg):
    nf = U.shape[1]
    sq = 0.0
    for n in range(perm.shape[0]):
        k = perm[n]
        uu = u[k]
        ii = i[k]
        pred = mu + bu[uu] + bi[ii]
        for f in range(nf):
            pred += U[uu, f] * V[ii, f]
        err = r[k] - pred
        sq += err * err
        bu[uu] += lr * (err - reg * bu[uu])
        bi[ii] += lr * (err - reg * bi[ii])
        for f in range(nf):
            uf = U[uu, f]
            vf = V[ii, f]
            U[uu, f] = uf + lr * (err * vf - reg * uf)
            V[ii, f] = vf + lr * (err * uf - reg * vf)
    return sq / perm.shape[0]


class BiasedMF:
    """Biased matrix factorization, serial SGD in numba (deterministic). Replaces the pure-Python
    SGD of src.models.svd, which is far too slow for tens of millions of ratings."""

    def __init__(self, n_factors=64, n_epochs=None, lr=None, reg=None, lr_decay=None, seed=config.RANDOM_SEED, log=print):
        self.n_factors = n_factors
        self.n_epochs = n_epochs or config.FULL_SVD_EPOCHS
        self.lr = lr or config.FULL_SVD_LR
        self.reg = reg or config.FULL_SVD_REG
        self.lr_decay = lr_decay or config.FULL_SVD_LR_DECAY
        self.seed = seed
        self.log = log

    def fit(self, u, i, r, n_users, n_items) -> "BiasedMF":
        rng = np.random.default_rng(self.seed)
        self.mu_ = float(r.mean(dtype=np.float64))
        self.U_ = rng.normal(0, 0.1, (n_users, self.n_factors)).astype(np.float32)
        self.V_ = rng.normal(0, 0.1, (n_items, self.n_factors)).astype(np.float32)
        self.bu_ = np.zeros(n_users, dtype=np.float32)
        self.bi_ = np.zeros(n_items, dtype=np.float32)
        self.item_seen_ = np.bincount(i, minlength=n_items) > 0
        self.user_seen_ = np.bincount(u, minlength=n_users) > 0
        lr = self.lr
        for ep in range(self.n_epochs):
            perm = rng.permutation(len(u)).astype(np.int32)
            mse = _sgd_epoch(u, i, r, perm, self.U_, self.V_, self.bu_, self.bi_, np.float32(self.mu_), np.float32(lr), np.float32(self.reg))
            del perm
            if ep % 5 == 0 or ep == self.n_epochs - 1:
                self.log(f"    SVD epoch {ep + 1}/{self.n_epochs} train RMSE {mse ** 0.5:.4f} (lr {lr:.4f})")
            lr *= self.lr_decay
        return self

    def predict(self, u, i, chunk: int = 2_000_000) -> np.ndarray:
        out = np.empty(len(u), dtype=np.float32)
        for a in range(0, len(u), chunk):
            uu, ii = u[a : a + chunk], i[a : a + chunk]
            ku, ki = self.user_seen_[uu], self.item_seen_[ii]
            # like Surprise: unknown user/item contribute no bias; the dot product needs both to be known
            p = self.mu_ + self.bu_[uu] * ku + self.bi_[ii] * ki + np.einsum("ij,ij->i", self.U_[uu], self.V_[ii]) * (ku & ki)
            out[a : a + chunk] = p
        return np.clip(out, 0.5, 5.0)

    def score_users(self, users: np.ndarray) -> np.ndarray:
        """Dense (len(users), n_items) score block (small chunks only)."""
        return self.mu_ + self.bu_[users][:, None] + self.bi_[None, :] + self.U_[users] @ self.V_.T


# --------------------------------------------------------------------------- implicit ALS
class ImplicitALSFull:
    """Same model as src.models.als.ImplicitALS (confidence 1 + alpha*rating), float32 + threads."""

    def __init__(self, n_factors, reg, iterations, alpha, threads=config.FULL_THREADS, seed=config.RANDOM_SEED, conf="rating"):
        self.n_factors, self.reg, self.iterations = n_factors, reg, iterations
        self.alpha, self.threads, self.seed = alpha, threads, seed
        self.conf = conf  # "rating": 1+alpha*r | "binary": 1+alpha | "bm25": 1+alpha*bm25(binary)

    def confidence(self, m: csr_matrix) -> csr_matrix:
        """Confidence matrix c_ui (implicit's solver treats stored values as c_ui)."""
        c = m.copy().astype(np.float32)
        if self.conf == "binary":
            c.data[:] = 1.0 + self.alpha
        elif self.conf == "bm25":
            from implicit.nearest_neighbours import bm25_weight

            b = c.copy()
            b.data[:] = 1.0
            c = bm25_weight(b, K1=100, B=0.8).tocsr().astype(np.float32)
            c.data = 1.0 + self.alpha * c.data
        else:
            c.data = (1.0 + self.alpha * c.data).astype(np.float32)
        return c

    def fit(self, train: csr_matrix) -> "ImplicitALSFull":
        from implicit.als import AlternatingLeastSquares
        from threadpoolctl import threadpool_limits

        self.train_ = train
        conf = self.confidence(train)
        with threadpool_limits(limits=1, user_api="blas"):  # implicit asks for a single BLAS thread
            self.model_ = AlternatingLeastSquares(
                factors=self.n_factors,
                regularization=self.reg,
                iterations=self.iterations,
                random_state=self.seed,
                use_native=True,
                use_cg=True,
                num_threads=self.threads,
                dtype=np.float32,
            )
            self.model_.fit(conf, show_progress=False)
        del conf
        return self

    def recommend_foldin(self, rows: csr_matrix, k: int = 20, batch: int = 2000) -> np.ndarray:
        """Strong generalization: user factors are re-computed from the given (unseen) users' rows."""
        from threadpoolctl import threadpool_limits

        out = np.full((rows.shape[0], k), -1, dtype=np.int32)
        with threadpool_limits(limits=1, user_api="blas"):
            for a in range(0, rows.shape[0], batch):
                blk = self.confidence(rows[a : a + batch])
                ids, _ = self.model_.recommend(
                    np.arange(blk.shape[0]), blk, N=k, filter_already_liked_items=True, recalculate_user=True
                )
                out[a : a + batch] = ids
        return out

    def recommend(self, users: np.ndarray, k: int = 20, batch: int = 2000) -> np.ndarray:
        from threadpoolctl import threadpool_limits

        out = np.full((len(users), k), -1, dtype=np.int32)
        with threadpool_limits(limits=1, user_api="blas"):
            for a in range(0, len(users), batch):
                ub = users[a : a + batch]
                ids, _ = self.model_.recommend(ub, self.train_[ub], N=k, filter_already_liked_items=True)
                out[a : a + batch] = ids
        return out


# --------------------------------------------------------------------------- top-k helper
def top_k_from_scores(scores: np.ndarray, seen_rows: csr_matrix, k: int = 20, min_score: float | None = None) -> np.ndarray:
    """scores: (b, n_cols) dense (modified in place). Masks seen items, returns (b, k) col ids sorted desc."""
    coo = seen_rows.tocoo()
    scores[coo.row, coo.col] = -np.inf
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    ps = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-ps, axis=1)
    top = np.take_along_axis(part, order, axis=1)
    ts = np.take_along_axis(ps, order, axis=1)
    top = top.astype(np.int32)
    bad = ~np.isfinite(ts)
    if min_score is not None:
        bad |= ts <= min_score
    top[bad] = -1
    return top


def recommend_dense(score_fn, users: np.ndarray, train: csr_matrix, k: int = 20, batch: int = 500) -> np.ndarray:
    out = np.full((len(users), k), -1, dtype=np.int32)
    for a in range(0, len(users), batch):
        ub = users[a : a + batch]
        out[a : a + batch, :k] = top_k_from_scores(score_fn(ub), train[ub], k)
    return out


# --------------------------------------------------------------------------- restricted item-kNN
class ItemKNNTop:
    """Cosine item-item CF restricted to the n_top most popular train items.

    Similarity is computed exactly by dense chunked products (X_chunk^T X_chunk), so memory is
    n_top^2 floats + one user chunk. Scoring is rated @ sim like src.models.knn.ItemKNN.recommend.
    """

    def __init__(self, n_top: int = config.FULL_ITEMKNN_ITEMS, user_chunk: int = 20_000):
        self.n_top = n_top
        self.user_chunk = user_chunk

    def fit(self, train: csr_matrix) -> "ItemKNNTop":
        counts = np.bincount(train.indices, minlength=train.shape[1])
        self.top_ = np.argsort(-counts, kind="stable")[: self.n_top].astype(np.int32)
        X = train[:, self.top_].tocsr()
        n = len(self.top_)
        S = np.zeros((n, n), dtype=np.float32)
        for a in range(0, X.shape[0], self.user_chunk):
            blk = X[a : a + self.user_chunk]
            blk = blk[np.diff(blk.indptr) > 0].toarray()
            S += blk.T @ blk
            del blk
        norm = np.sqrt(np.diag(S)).astype(np.float32)
        norm[norm == 0] = 1.0
        S /= norm[:, None]
        S /= norm[None, :]
        np.fill_diagonal(S, 0.0)
        self.sim_ = S
        self.X_ = X
        return self

    def recommend(self, users: np.ndarray, k: int = 20, batch: int = 1000) -> np.ndarray:
        out = np.full((len(users), k), -1, dtype=np.int32)
        for a in range(0, len(users), batch):
            ub = users[a : a + batch]
            rated = self.X_[ub]
            scores = rated.toarray() @ self.sim_
            top = top_k_from_scores(scores, rated, k, min_score=0.0)
            out[a : a + batch] = np.where(top >= 0, self.top_[np.maximum(top, 0)], -1)
        return out


# --------------------------------------------------------------------------- content TF-IDF
class ContentTFIDF:
    """Rating-weighted TF-IDF profile (ratings >= 4, weight = rating - 3) — vectorized version of
    src.models.content.ContentBasedRecommender, built only for the users that are evaluated."""

    def __init__(self, max_features: int = 20000):
        self.max_features = max_features

    def fit(self, item_text: list[str]) -> "ContentTFIDF":
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(max_features=self.max_features, stop_words="english", dtype=np.float32)
        self.T_ = vec.fit_transform(item_text).tocsr()
        self.TT_ = self.T_.T.tocsr()
        return self

    def recommend_rows(self, rows: csr_matrix, k: int = 20, batch: int = 500) -> np.ndarray:
        """Binary-feedback version for strong generalization: profile = mean TF-IDF of the user's fold-in items."""
        out = np.full((rows.shape[0], k), -1, dtype=np.int32)
        for a in range(0, rows.shape[0], batch):
            blk = rows[a : a + batch]
            cnt = np.asarray(blk.sum(axis=1)).ravel()
            scores = np.asarray(((blk @ self.T_) @ self.TT_).todense(), dtype=np.float32)
            top = top_k_from_scores(scores, blk, k, min_score=0.0)
            top[cnt <= 0] = -1
            out[a : a + batch] = top
        return out

    def recommend(self, users: np.ndarray, train: csr_matrix, k: int = 20, batch: int = 500) -> np.ndarray:
        out = np.full((len(users), k), -1, dtype=np.int32)
        thr = config.HIGH_RATING_THRESHOLD
        for a in range(0, len(users), batch):
            ub = users[a : a + batch]
            rows = train[ub]
            W = rows.copy()
            W.data = np.where(W.data >= thr, W.data - (thr - 1.0), 0.0).astype(np.float32)
            W.eliminate_zeros()
            wsum = np.asarray(W.sum(axis=1)).ravel()
            prof = W @ self.T_
            scores = np.asarray((prof @ self.TT_).todense(), dtype=np.float32)
            top = top_k_from_scores(scores, rows, k, min_score=0.0)
            top[wsum <= 0] = -1
            out[a : a + batch] = top
        return out
