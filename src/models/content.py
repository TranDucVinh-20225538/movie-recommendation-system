from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config


class ContentBasedRecommender:
    def __init__(self, max_features: int = 20000):
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
        self.movie_ids_: np.ndarray | None = None
        self.tfidf_: object = None
        self.id_to_idx_: dict[int, int] = {}
        self.titles_: dict[int, str] = {}

    def fit(self, movies: pd.DataFrame, ratings: pd.DataFrame) -> "ContentBasedRecommender":
        movies = movies.drop_duplicates("movieId").copy()
        self.movie_ids_ = movies["movieId"].astype(int).to_numpy()
        self.titles_ = dict(zip(movies["movieId"].astype(int), movies["title"].astype(str)))
        self.tfidf_ = self.vectorizer.fit_transform(movies["text"].fillna(""))
        self.id_to_idx_ = {int(mid): i for i, mid in enumerate(self.movie_ids_)}

        self.user_liked_: dict[int, list[int]] = {}
        liked = ratings[ratings["rating"] >= config.HIGH_RATING_THRESHOLD]
        for uid, grp in liked.groupby("userId"):
            items = grp.sort_values("rating", ascending=False)["movieId"].astype(int).tolist()
            self.user_liked_[int(uid)] = items
        return self

    def recommend(
        self,
        user_id: int,
        seen_items: set[int],
        k: int = 20,
    ) -> list[int]:
        assert self.tfidf_ is not None and self.movie_ids_ is not None
        liked = self.user_liked_.get(int(user_id), [])
        if not liked:
            return []
        vecs = []
        for mid in liked[:10]:
            idx = self.id_to_idx_.get(mid)
            if idx is not None:
                vecs.append(self.tfidf_[idx])
        if not vecs:
            return []
        profile = sum(vecs) / len(vecs)
        from sklearn.metrics.pairwise import linear_kernel

        scores = linear_kernel(profile, self.tfidf_).ravel()
        ranked = np.argsort(-scores)
        out = []
        for idx in ranked:
            item = int(self.movie_ids_[idx])
            if item in seen_items:
                continue
            out.append(item)
            if len(out) >= k:
                break
        return out

    def title(self, movie_id: int) -> str:
        return self.titles_.get(int(movie_id), str(movie_id))