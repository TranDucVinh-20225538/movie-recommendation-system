from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.matrices import build_rating_matrix


class ImplicitALS:
    """
    Weighted ALS for implicit feedback (Hu et al., 2008).
    Preference p_ui = 1 if rated else 0; confidence c_ui = 1 + alpha * r_ui (or 1 if unrated).
    """

    def __init__(
        self,
        n_factors: int = 40,
        reg: float = 0.1,
        iterations: int = 15,
        alpha: float = 40.0,
        seed: int = 42,
    ):
        self.n_factors = n_factors
        self.reg = reg
        self.iterations = iterations
        self.alpha = alpha
        self.seed = seed
        self.rm_ = None
        self.user_factors_: np.ndarray | None = None
        self.item_factors_: np.ndarray | None = None

    def fit(self, ratings: pd.DataFrame) -> "ImplicitALS":
        rng = np.random.default_rng(self.seed)
        self.rm_ = build_rating_matrix(ratings)
        mat = self.rm_.matrix.tocsr()
        n_users, n_items = self.rm_.n_users, self.rm_.n_items

        P = rng.normal(0, 0.01, (n_users, self.n_factors))
        Q = rng.normal(0, 0.01, (n_items, self.n_factors))
        eye = np.eye(self.n_factors) * self.reg

        for _ in range(self.iterations):
            for u in range(n_users):
                row = mat[u]
                Cu = np.ones(n_items, dtype=np.float64)
                Pu = np.zeros(n_items, dtype=np.float64)
                if row.nnz:
                    idx = row.indices
                    Cu[idx] = 1.0 + self.alpha * row.data
                    Pu[idx] = 1.0
                CuQ = Q * Cu[:, np.newaxis]
                A = CuQ.T @ Q + eye
                b = CuQ.T @ Pu
                P[u] = np.linalg.solve(A, b)

            for i in range(n_items):
                col = mat[:, i].tocsr()
                Ci = np.ones(n_users, dtype=np.float64)
                Pi = np.zeros(n_users, dtype=np.float64)
                if col.nnz:
                    idx = col.indices
                    Ci[idx] = 1.0 + self.alpha * col.data
                    Pi[idx] = 1.0
                CiP = P * Ci[:, np.newaxis]
                A = CiP.T @ P + eye
                b = CiP.T @ Pi
                Q[i] = np.linalg.solve(A, b)

        self.user_factors_ = P
        self.item_factors_ = Q
        return self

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
        scores = self.user_factors_[ui] @ self.item_factors_.T
        ranked = np.argsort(-scores)
        out = []
        for ii in ranked:
            item = int(self.rm_.item_ids[ii])
            if item in seen_items:
                continue
            out.append(item)
            if len(out) >= k:
                break
        return out