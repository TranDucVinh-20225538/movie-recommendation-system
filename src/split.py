from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src import config


@dataclass
class SplitBundle:
    train: pd.DataFrame
    test: pd.DataFrame
    test_warm: pd.DataFrame
    test_drop_stats: dict
    val: pd.DataFrame | None = None
    val_users: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = field(default_factory=dict)


def per_user_temporal_split(
    ratings: pd.DataFrame,
    train_frac: float = config.TRAIN_FRAC,
    min_ratings_for_split: int = config.MIN_USER_RATINGS_FOR_SPLIT,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    For each user: sort by time, first train_frac -> train, remainder -> test.
    Users with < min_ratings_for_split interactions go entirely to train.
    """
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    users_train_only = 0
    users_with_test = 0

    for uid, grp in ratings.groupby("userId"):
        grp = grp.sort_values("timestamp")
        if len(grp) < min_ratings_for_split:
            train_parts.append(grp)
            users_train_only += 1
            continue
        cut = int(len(grp) * train_frac)
        cut = max(cut, 1)
        if cut >= len(grp):
            cut = len(grp) - 1
        train_parts.append(grp.iloc[:cut])
        test_parts.append(grp.iloc[cut:])
        users_with_test += 1

    train = pd.concat(train_parts, ignore_index=True) if train_parts else ratings.iloc[0:0]
    test = pd.concat(test_parts, ignore_index=True) if test_parts else ratings.iloc[0:0]

    meta = {
        "split_type": "per_user_temporal",
        "min_ratings_for_split": min_ratings_for_split,
        "train_frac": train_frac,
        "users_train_only": users_train_only,
        "users_with_test": users_with_test,
    }
    return train, test, meta


def restrict_warm_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Keep test rows whose user appears in train and whose item appears in train catalog."""
    train_users = set(train["userId"].unique())
    train_items = set(train["movieId"].unique())
    warm = test[test["userId"].isin(train_users) & test["movieId"].isin(train_items)].copy()
    cold_item_rows = test[
        test["userId"].isin(train_users) & ~test["movieId"].isin(train_items)
    ]
    stats = {
        "test_rows_raw": len(test),
        "test_rows_warm": len(warm),
        "test_rows_dropped_cold_item": len(test) - len(warm),
        "test_drop_fraction": 1.0 - (len(warm) / len(test) if len(test) else 0.0),
        "test_users_raw": test["userId"].nunique(),
        "test_users_warm": warm["userId"].nunique(),
        "cold_item_only_in_test": len(cold_item_rows),
    }
    return warm, stats


def per_user_temporal_val_split(
    train: pd.DataFrame,
    train_frac: float = config.VAL_FRAC_PER_USER,
    min_ratings: int = 5,
) -> dict[int, tuple[pd.DataFrame, pd.DataFrame]]:
    """Per-user chronological split inside train for hyperparameter tuning."""
    splits: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for uid, grp in train.groupby("userId"):
        grp = grp.sort_values("timestamp")
        if len(grp) < min_ratings:
            splits[int(uid)] = (grp, grp.iloc[0:0])
            continue
        cut = int(len(grp) * train_frac)
        cut = max(cut, 1)
        if cut >= len(grp):
            cut = len(grp) - 1
        splits[int(uid)] = (grp.iloc[:cut], grp.iloc[cut:])
    return splits


def make_splits(ratings: pd.DataFrame, with_val: bool = True) -> SplitBundle:
    train, test, split_meta = per_user_temporal_split(ratings)
    test_warm, drop_stats = restrict_warm_test(train, test)
    stats = {**split_meta, **drop_stats}
    bundle = SplitBundle(
        train=train,
        test=test,
        test_warm=test_warm,
        test_drop_stats=stats,
    )
    if with_val:
        bundle.val_users = per_user_temporal_val_split(train)
        val_rows = []
        for _uid, (_tr, va) in bundle.val_users.items():
            if len(va):
                val_rows.append(va)
        bundle.val = pd.concat(val_rows, ignore_index=True) if val_rows else train.iloc[0:0]
    return bundle


def subsample_train_per_user(
    train: pd.DataFrame,
    fraction: float,
) -> pd.DataFrame:
    """Take the first `fraction` of each user's chronological train ratings."""
    if fraction >= 1.0:
        return train.copy()
    parts: list[pd.DataFrame] = []
    for _uid, grp in train.groupby("userId"):
        grp = grp.sort_values("timestamp")
        n = max(1, int(len(grp) * fraction))
        parts.append(grp.iloc[:n])
    return pd.concat(parts, ignore_index=True)


# Legacy name used by older code paths
subsample_train_chronological = subsample_train_per_user