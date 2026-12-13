from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.utils import director_from_crew, names_from_json


def _iterative_filter(
    ratings: pd.DataFrame,
    min_user: int,
    min_item: int,
) -> pd.DataFrame:
    df = ratings.copy()
    while True:
        user_counts = df.groupby("userId").size()
        item_counts = df.groupby("movieId").size()
        keep_users = user_counts[user_counts >= min_user].index
        keep_items = item_counts[item_counts >= min_item].index
        filtered = df[df["userId"].isin(keep_users) & df["movieId"].isin(keep_items)]
        if len(filtered) == len(df):
            return filtered
        df = filtered


def load_ratings_with_links(
    ratings_path: Path | None = None,
    links_path: Path | None = None,
) -> pd.DataFrame:
    ratings_path = ratings_path or config.DATA_RAW / "ratings_small.csv"
    links_path = links_path or config.DATA_RAW / "links_small.csv"

    ratings = pd.read_csv(ratings_path)
    links = pd.read_csv(links_path)
    links["tmdbId"] = pd.to_numeric(links["tmdbId"], errors="coerce")

    merged = ratings.merge(links[["movieId", "tmdbId"]], on="movieId", how="inner")
    merged = merged.dropna(subset=["tmdbId"])
    merged["tmdbId"] = merged["tmdbId"].astype(int)
    return merged


def filter_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    df = _iterative_filter(
        ratings,
        config.MIN_USER_RATINGS,
        config.MIN_ITEM_RATINGS,
    )
    return df.sort_values("timestamp").reset_index(drop=True)


def build_movie_content_table(
    movies_meta_path: Path | None = None,
    credits_path: Path | None = None,
    keywords_path: Path | None = None,
    links_path: Path | None = None,
) -> pd.DataFrame:
    movies_meta_path = movies_meta_path or config.DATA_RAW / "movies_metadata.csv"
    credits_path = credits_path or config.DATA_RAW / "credits.csv"
    keywords_path = keywords_path or config.DATA_RAW / "keywords.csv"
    links_path = links_path or config.DATA_RAW / "links_small.csv"

    meta = pd.read_csv(movies_meta_path, low_memory=False)
    meta["id"] = pd.to_numeric(meta["id"], errors="coerce")
    meta = meta.dropna(subset=["id"])
    meta["id"] = meta["id"].astype(int)

    credits = pd.read_csv(credits_path)
    credits["id"] = pd.to_numeric(credits["id"], errors="coerce")
    credits = credits.dropna(subset=["id"])
    credits["id"] = credits["id"].astype(int)

    keywords = pd.read_csv(keywords_path)
    keywords["id"] = pd.to_numeric(keywords["id"], errors="coerce")
    keywords = keywords.dropna(subset=["id"])
    keywords["id"] = keywords["id"].astype(int)

    links = pd.read_csv(links_path)
    links["tmdbId"] = pd.to_numeric(links["tmdbId"], errors="coerce")
    links = links.dropna(subset=["tmdbId"])
    links["tmdbId"] = links["tmdbId"].astype(int)

    content = (
        meta[["id", "title", "genres", "overview"]]
        .merge(credits[["id", "cast", "crew"]], on="id", how="left")
        .merge(keywords[["id", "keywords"]], on="id", how="left", suffixes=("", "_kw"))
    )

    content["genres_text"] = content["genres"].map(
        lambda x: " ".join(names_from_json(x))
    )
    content["keywords_text"] = content["keywords"].map(
        lambda x: " ".join(names_from_json(x))
    )
    content["cast_text"] = content["cast"].map(
        lambda x: " ".join(names_from_json(x, limit=5))
    )
    content["director"] = content["crew"].map(director_from_crew)

    content["text"] = (
        content["genres_text"].fillna("")
        + " "
        + content["overview"].fillna("").astype(str)
        + " "
        + content["keywords_text"].fillna("")
        + " "
        + content["cast_text"].fillna("")
        + " "
        + content["director"].fillna("")
    ).str.replace(r"\s+", " ", regex=True).str.strip()

    movie_map = links[["movieId", "tmdbId"]].drop_duplicates("movieId")
    out = movie_map.merge(content, left_on="tmdbId", right_on="id", how="inner")
    out = out[["movieId", "tmdbId", "title", "text"]].drop_duplicates("movieId")
    return out


def run_preprocess(save: bool = True) -> dict[str, pd.DataFrame]:
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    raw = load_ratings_with_links()
    ratings = filter_ratings(raw)
    movies = build_movie_content_table()

    # Keep only movies that appear in ratings
    movies = movies[movies["movieId"].isin(ratings["movieId"].unique())]

    if save:
        ratings.to_csv(config.DATA_PROCESSED / "ratings_clean.csv", index=False)
        movies.to_csv(config.DATA_PROCESSED / "movies_content.csv", index=False)

    stats = {
        "n_ratings_raw_linked": len(raw),
        "n_ratings_filtered": len(ratings),
        "n_users": ratings["userId"].nunique(),
        "n_movies": ratings["movieId"].nunique(),
        "n_movies_with_content": len(movies),
    }
    return {"ratings": ratings, "movies": movies, "stats": stats}


if __name__ == "__main__":
    result = run_preprocess()
    print(result["stats"])