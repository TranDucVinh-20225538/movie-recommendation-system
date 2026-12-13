from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src import config


class ContentBasedRecommender:
    def __init__(self, max_features: int = 20000):
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
        self.movie_ids_: np.ndarray | None = None
        self.tfidf_: object = None
        self.id_to_idx_: dict[int, int] = {}
        self.titles_: dict[int, str] = {}
        self.user_profiles_: dict[int, np.ndarray] = {}

    def fit(self, movies: pd.DataFrame, ratings: pd.DataFrame) -> "ContentBasedRecommender":
        movies = movies.drop_duplicates("movieId").copy()
        self.movie_ids_ = movies["movieId"].astype(int).to_numpy()
        self.titles_ = dict(zip(movies["movieId"].astype(int), movies["title"].astype(str)))
        self.tfidf_ = self.vectorizer.fit_transform(movies["text"].fillna(""))
        self.id_to_idx_ = {int(mid): i for i, mid in enumerate(self.movie_ids_)}

        self.user_profiles_ = {}
        liked = ratings[ratings["rating"] >= config.HIGH_RATING_THRESHOLD]
        for uid, grp in liked.groupby("userId"):
            weights = []
            vecs = []
            for _row in grp.itertuples():
                mid = int(_row.movieId)
                idx = self.id_to_idx_.get(mid)
                if idx is None:
                    continue
                w = float(_row.rating) - (config.HIGH_RATING_THRESHOLD - 1.0)
                vecs.append(self.tfidf_[idx].toarray().ravel() * w)
                weights.append(w)
            if not vecs:
                continue
            profile = np.sum(vecs, axis=0) / max(sum(weights), 1e-9)
            self.user_profiles_[int(uid)] = profile
        return self

    def recommend(
        self,
        user_id: int,
        seen_items: set[int],
        k: int = 20,
    ) -> list[int]:
        assert self.tfidf_ is not None and self.movie_ids_ is not None
        profile = self.user_profiles_.get(int(user_id))
        if profile is None:
            return []
        scores = linear_kernel(profile.reshape(1, -1), self.tfidf_).ravel()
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