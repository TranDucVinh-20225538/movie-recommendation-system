#!/usr/bin/env python3
"""CLI demo: Top-10 recommendations for a user."""

from __future__ import annotations

import argparse

from src import config
from src.data.preprocess import run_preprocess
from src.experiment.common import user_seen_items
from src.models.als import ImplicitALS
from src.models.content import ContentBasedRecommender
from src.split import make_splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-id", type=int, default=None, help="MovieLens userId")
    args = parser.parse_args()

    out = run_preprocess(save=True)
    ratings = out["ratings"]
    movies = out["movies"]
    bundle = make_splits(ratings, with_val=False)
    seen = user_seen_items(bundle.train)

    uid = args.user_id
    if uid is None:
        uid = int(bundle.train["userId"].value_counts().index[0])
    if uid not in seen:
        raise SystemExit(f"User {uid} not in training set; pick another --user-id")

    als = ImplicitALS().fit(bundle.train)
    cb = ContentBasedRecommender().fit(movies, bundle.train)

    title_map = dict(zip(movies["movieId"].astype(int), movies["title"].astype(str)))

    def show(name: str, rec: list[int]) -> None:
        print(f"\n=== {name} — Top 10 for user {uid} ===")
        for i, mid in enumerate(rec[:10], 1):
            print(f"{i:2d}. [{mid}] {title_map.get(mid, mid)}")

    show("ALS", als.recommend(uid, seen[uid], k=10))
    show("Content-Based", cb.recommend(uid, seen[uid], k=10))


if __name__ == "__main__":
    main()