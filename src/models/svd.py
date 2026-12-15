from __future__ import annotations

import numpy as np
import pandas as pd

from src.matrices import build_rating_matrix


class MatrixFactorizationSVD:
    """Biased matrix factorization trained with SGD (rating prediction)."""

    def __init__(
        self,
        n_factors: int = 40,
        n_epochs: int = 25,
        lr: float = 0.01,
        reg: float = 0.02,
        seed: int = 42,
    ):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.seed = seed
        self.rm_ = None
        self.user_factors_: np.ndarray | None = None
        self.item_factors_: np.ndarray | None = None
        self.user_bias_: np.ndarray | None = None
        self.item_bias_: np.ndarray | None = None
        self.global_mean_: float = 0.0

    def fit(self, ratings: pd.DataFrame) -> "MatrixFactorizationSVD":
        rng = np.random.default_rng(self.seed)
        self.rm_ = build_rating_matrix(ratings)
        n_users, n_items = self.rm_.n_users, self.rm_.n_items
        self.global_mean_ = self.rm_.global_mean
        scale = 0.1
        self.user_factors_ = rng.normal(0, scale, (n_users, self.n_factors))
        self.item_factors_ = rng.normal(0, scale, (n_items, self.n_factors))
        self.user_bias_ = np.zeros(n_users)
        self.item_bias_ = np.zeros(n_items)

        coo = self.rm_.matrix.tocoo()
        idx = np.arange(len(coo.data))
        for _epoch in range(self.n_epochs):
            rng.shuffle(idx)
            for k in idx:
                u = coo.row[k]
                i = coo.col[k]
                r = coo.data[k]
                pred = (
                    self.global_mean_
                    + self.user_bias_[u]
                    + self.item_bias_[i]
                    + self.user_factors_[u] @ self.item_factors_[i]
                )
                err = r - pred
                u_f = self.user_factors_[u].copy()
                self.user_bias_[u] += self.lr * (err - self.reg * self.user_bias_[u])
                self.item_bias_[i] += self.lr * (err - self.reg * self.item_bias_[i])
                self.user_factors_[u] += self.lr * (
                    err * self.item_factors_[i] - self.reg * self.user_factors_[u]
                )
                self.item_factors_[i] += self.lr * (
                    err * u_f - self.reg * self.item_factors_[i]
                )
        return self

    def _predict_index(self, ui: int, ii: int) -> float:
        assert self.user_factors_ is not None and self.item_factors_ is not None
        return float(
            self.global_mean_
            + self.user_bias_[ui]
            + self.item_bias_[ii]
            + self.user_factors_[ui] @ self.item_factors_[ii]
        )

    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        assert self.rm_ is not None
        out = []
        for u, m in zip(user_ids, item_ids):
            ui = self.rm_.user_index.get(int(u))
            ii = self.rm_.item_index.get(int(m))
            if ui is None or ii is None:
                out.append(self.global_mean_)
            else:
                out.append(self._predict_index(ui, ii))
        return np.clip(np.array(out, dtype=float), 0.5, 5.0)

    def recommend(
        self,
        user_id: int,
        seen_items: set[int],
        k: int = 20,
    ) -> list[int]:
        assert self.rm_ is not None and self.user_factors_ is not None
        ui = self.rm_.user_index.get(int(user_id))
        if ui is None:
            return []
        scores = (
            self.global_mean_
            + self.user_bias_[ui]
            + self.item_bias_
            + self.user_factors_[ui] @ self.item_factors_.T
        )
        ranked_idx = np.argsort(-scores)
        rec = []
        for ii in ranked_idx:
            item = int(self.rm_.item_ids[ii])
            if item in seen_items:
                continue
            rec.append(item)
            if len(rec) >= k:
                break
        return rec