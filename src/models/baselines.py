from __future__ import annotations

import numpy as np
import pandas as pd

from src.matrices import RatingMatrix, build_rating_matrix


class GlobalMeanBaseline:
    def fit(self, ratings: pd.DataFrame) -> "GlobalMeanBaseline":
        self.mean_ = float(ratings["rating"].mean())
        return self

    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        return np.full(len(user_ids), self.mean_, dtype=float)


class BiasedBaseline:
    def __init__(self, reg: float = 5.0):
        self.reg = reg

    def fit(self, ratings: pd.DataFrame) -> "BiasedBaseline":
        self.global_mean_ = float(ratings["rating"].mean())
        user_grp = ratings.groupby("userId")["rating"]
        item_grp = ratings.groupby("movieId")["rating"]
        self.user_bias_ = (user_grp.mean() - self.global_mean_).to_dict()
        self.item_bias_ = (item_grp.mean() - self.global_mean_).to_dict()
        self.n_user_ = user_grp.count().to_dict()
        self.n_item_ = item_grp.count().to_dict()
        return self

    def predict_one(self, user_id: int, item_id: int) -> float:
        bu = self.user_bias_.get(user_id, 0.0) * (
            self.n_user_.get(user_id, 0) / (self.n_user_.get(user_id, 0) + self.reg)
        )
        bi = self.item_bias_.get(item_id, 0.0) * (
            self.n_item_.get(item_id, 0) / (self.n_item_.get(item_id, 0) + self.reg)
        )
        return self.global_mean_ + bu + bi

    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        return np.array(
            [self.predict_one(int(u), int(m)) for u, m in zip(user_ids, item_ids)],
            dtype=float,
        )


class MostPopularRecommender:
    def fit(self, ratings: pd.DataFrame) -> "MostPopularRecommender":
        counts = ratings.groupby("movieId").size().sort_values(ascending=False)
        self.popular_items_ = counts.index.astype(int).tolist()
        return self

    def recommend(
        self,
        user_id: int,
        seen_items: set[int],
        k: int = 20,
    ) -> list[int]:
        out = []
        for item in self.popular_items_:
            if item in seen_items:
                continue
            out.append(int(item))
            if len(out) >= k:
                break
        return out

    def recommend_batch(
        self,
        user_seen: dict[int, set[int]],
        k: int = 20,
    ) -> dict[int, list[int]]:
        return {uid: self.recommend(uid, seen, k=max(k, 20)) for uid, seen in user_seen.items()}