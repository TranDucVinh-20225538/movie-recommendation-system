from __future__ import annotations

import numpy as np
import pandas as pd

from src.matrices import build_rating_matrix


class ImplicitALS:
    """
    Weighted implicit ALS (Hu et al.) via the `implicit` library.
    Confidence on observed ratings: c = 1 + alpha * rating; unobserved implicit conf = 1.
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
        self.model_ = None

    def fit(self, ratings: pd.DataFrame) -> "ImplicitALS":
        from implicit.als import AlternatingLeastSquares

        self.rm_ = build_rating_matrix(ratings)
        user_items = self.rm_.matrix.tocsr().astype(np.float64).copy()
        # implicit treats non-zero entries as confidence weights (not ratings as preference)
        user_items.data = 1.0 + self.alpha * user_items.data

        self.model_ = AlternatingLeastSquares(
            factors=self.n_factors,
            regularization=self.reg,
            iterations=self.iterations,
            random_state=self.seed,
            use_native=True,
            use_cg=True,
        )
        self.model_.fit(user_items, show_progress=False)
        return self

    def recommend(
        self,
        user_id: int,
        seen_items: set[int],
        k: int = 20,
    ) -> list[int]:
        assert self.rm_ is not None and self.model_ is not None
        ui = self.rm_.user_index.get(int(user_id))
        if ui is None:
            return []
        user_items = self.rm_.matrix.tocsr().astype(np.float64)
        ids, _scores = self.model_.recommend(
            ui,
            user_items[ui],
            N=k + len(seen_items),
            filter_already_liked_items=True,
        )
        out = []
        for ii in ids:
            item = int(self.rm_.item_ids[ii])
            if item in seen_items:
                continue
            out.append(item)
            if len(out) >= k:
                break
        return out