from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


@dataclass
class RatingMatrix:
    user_ids: np.ndarray
    item_ids: np.ndarray
    user_index: dict[int, int]
    item_index: dict[int, int]
    matrix: csr_matrix
    user_means: np.ndarray
    global_mean: float

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)


def build_rating_matrix(ratings: pd.DataFrame) -> RatingMatrix:
    user_ids = np.sort(ratings["userId"].unique())
    item_ids = np.sort(ratings["movieId"].unique())
    user_index = {int(u): i for i, u in enumerate(user_ids)}
    item_index = {int(m): i for i, m in enumerate(item_ids)}

    rows = ratings["userId"].map(user_index).to_numpy()
    cols = ratings["movieId"].map(item_index).to_numpy()
    data = ratings["rating"].to_numpy(dtype=np.float64)

    mat = csr_matrix((data, (rows, cols)), shape=(len(user_ids), len(item_ids)))
    user_means = np.array(mat.mean(axis=1)).ravel()
    user_means = np.where(np.isnan(user_means), mat.mean(), user_means)
    global_mean = float(data.mean())
    return RatingMatrix(
        user_ids=user_ids,
        item_ids=item_ids,
        user_index=user_index,
        item_index=item_index,
        matrix=mat,
        user_means=user_means,
        global_mean=global_mean,
    )