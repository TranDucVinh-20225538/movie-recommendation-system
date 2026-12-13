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


def temporal_global_split(ratings: pd.DataFrame, train_frac: float = config.TRAIN_FRAC) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = ratings.sort_values("timestamp").reset_index(drop=True)
    cut = int(len(df) * train_frac)
    train = df.iloc[:cut].copy()
    test = df.iloc[cut:].copy()
    return train, test


def restrict_warm_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    train_users = set(train["userId"].unique())
    train_items = set(train["movieId"].unique())
    warm = test[test["userId"].isin(train_users) & test["movieId"].isin(train_items)].copy()
    stats = {
        "test_rows_raw": len(test),
        "test_rows_warm": len(warm),
        "test_rows_dropped": len(test) - len(warm),
        "test_drop_fraction": 1.0 - (len(warm) / len(test) if len(test) else 0.0),
        "test_users_raw": test["userId"].nunique(),
        "test_users_warm": warm["userId"].nunique(),
        "cold_start_users_dropped": test["userId"].nunique() - warm["userId"].nunique(),
    }
    return warm, stats


def per_user_temporal_val_split(
    train: pd.DataFrame,
    train_frac: float = config.VAL_FRAC_PER_USER,
) -> dict[int, tuple[pd.DataFrame, pd.DataFrame]]:
    """Per-user chronological 80/20 inside train for hyperparameter tuning."""
    splits: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for uid, grp in train.groupby("userId"):
        grp = grp.sort_values("timestamp")
        if len(grp) < 4:
            splits[uid] = (grp, grp.iloc[0:0])
            continue
        cut = max(1, int(len(grp) * train_frac))
        if cut >= len(grp):
            cut = len(grp) - 1
        splits[uid] = (grp.iloc[:cut], grp.iloc[cut:])
    return splits


def make_splits(ratings: pd.DataFrame, with_val: bool = True) -> SplitBundle:
    train, test = temporal_global_split(ratings)
    test_warm, drop_stats = restrict_warm_test(train, test)
    bundle = SplitBundle(
        train=train,
        test=test,
        test_warm=test_warm,
        test_drop_stats=drop_stats,
    )
    if with_val:
        bundle.val_users = per_user_temporal_val_split(train)
        val_rows = []
        for _uid, (_tr, va) in bundle.val_users.items():
            if len(va):
                val_rows.append(va)
        bundle.val = pd.concat(val_rows, ignore_index=True) if val_rows else train.iloc[0:0]
    return bundle


def subsample_train_chronological(train: pd.DataFrame, fraction: float) -> pd.DataFrame:
    if fraction >= 1.0:
        return train.copy()
    n = max(1, int(len(train) * fraction))
    return train.iloc[:n].copy()