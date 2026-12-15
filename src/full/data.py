"""Memory-efficient loading, filtering and per-user temporal split for the FULL ratings.csv.

Everything is kept as flat numpy arrays (int32 / float32) — no Python dict or DataFrame row per
rating. Peak RAM while loading ~= 4 compact arrays of N rows (16 bytes/rating) plus one sort index.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src import config

_MAX_USER_ID = 1 << 22  # size of the user-sampling lookup table (ids in this dataset are < 300k)


@dataclass
class FullData:
    n_users: int
    n_items: int
    item_ids: np.ndarray  # item index -> original movieId (int32)
    # train: sorted by (user, timestamp)
    train_u: np.ndarray
    train_i: np.ndarray
    train_r: np.ndarray
    train_pos: np.ndarray  # rank of the row inside its user's chronological train history
    train_counts: np.ndarray  # per-user number of train rows
    # warm test: sorted by (user, timestamp)
    test_u: np.ndarray
    test_i: np.ndarray
    test_r: np.ndarray
    test_ptr: np.ndarray  # (n_users + 1,) offsets into the test arrays
    stats: dict = field(default_factory=dict)


def _log(msg: str) -> None:
    print(f"[data {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_ratings(
    path: Path,
    max_rows: int | None = None,
    user_frac: float | None = None,
    seed: int = config.RANDOM_SEED,
    chunksize: int = 4_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Stream ratings.csv in chunks into compact arrays. Returns u, i, r, t and raw row count.

    max_rows:  only read the first N rows (quick smoke tests).
    user_frac: keep a random (seeded) fraction of the users, with ALL of their ratings.
    """
    keep_user = None
    if user_frac is not None and user_frac < 1.0:
        keep_user = np.random.default_rng(seed).random(_MAX_USER_ID) < user_frac

    us, its, rs, ts = [], [], [], []
    raw_rows = 0
    reader = pd.read_csv(
        path,
        usecols=["userId", "movieId", "rating", "timestamp"],
        dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32, "timestamp": np.int64},
        chunksize=chunksize,
        nrows=max_rows,
    )
    for chunk in reader:
        raw_rows += len(chunk)
        u = chunk["userId"].to_numpy()
        if keep_user is not None:
            m = keep_user[u]
            chunk = chunk[m]
            u = u[m]
        us.append(u)
        its.append(chunk["movieId"].to_numpy())
        rs.append(chunk["rating"].to_numpy())
        ts.append(chunk["timestamp"].to_numpy().astype(np.int32))  # epoch seconds < 2^31
        del chunk
    u = np.concatenate(us)
    del us
    i = np.concatenate(its)
    del its
    r = np.concatenate(rs)
    del rs
    t = np.concatenate(ts)
    del ts
    return u, i, r, t, raw_rows


def iterative_filter(
    u: np.ndarray, i: np.ndarray, min_user: int, min_item: int
) -> np.ndarray:
    """Boolean keep-mask: iteratively drop users < min_user and items < min_item ratings."""
    keep = np.ones(len(u), dtype=bool)
    # dense ids for bincount
    _, ui = np.unique(u, return_inverse=True)
    _, ii = np.unique(i, return_inverse=True)
    ui = ui.astype(np.int32)
    ii = ii.astype(np.int32)
    n_u, n_i = int(ui.max()) + 1, int(ii.max()) + 1
    while True:
        uc = np.bincount(ui[keep], minlength=n_u)
        ic = np.bincount(ii[keep], minlength=n_i)
        new_keep = keep & (uc[ui] >= min_user) & (ic[ii] >= min_item)
        if new_keep.sum() == keep.sum():
            return keep
        keep = new_keep


def load_full_data(
    ratings_path: Path,
    max_rows: int | None = None,
    user_frac: float | None = None,
    min_user: int = config.FULL_MIN_USER_RATINGS,
    min_item: int = config.FULL_MIN_ITEM_RATINGS,
    train_frac: float = config.TRAIN_FRAC,
    seed: int = config.RANDOM_SEED,
) -> FullData:
    t0 = time.time()
    u, i, r, t, raw_rows = read_ratings(ratings_path, max_rows, user_frac, seed)
    stats: dict = {
        "raw_rows_read": int(raw_rows),
        "rows_after_user_sampling": int(len(u)),
        "users_after_user_sampling": int(len(np.unique(u))),
        "items_after_user_sampling": int(len(np.unique(i))),
        "user_frac": user_frac,
        "max_rows": max_rows,
        "min_user_ratings": min_user,
        "min_item_ratings": min_item,
    }
    _log(f"read {raw_rows:,} rows, kept {len(u):,} ({time.time() - t0:.0f}s)")

    keep = iterative_filter(u, i, min_user, min_item)
    u, i, r, t = u[keep], i[keep], r[keep], t[keep]
    del keep
    # contiguous ids
    user_ids, u = np.unique(u, return_inverse=True)
    item_ids, i = np.unique(i, return_inverse=True)
    u = u.astype(np.int32)
    i = i.astype(np.int32)
    n_users, n_items = len(user_ids), len(item_ids)
    stats.update(
        rows_after_filter=int(len(u)),
        users_after_filter=int(n_users),
        items_after_filter=int(n_items),
    )
    _log(f"after filter (>= {min_user}/user, >= {min_item}/item): {len(u):,} rows, {n_users:,} users, {n_items:,} items")

    # chronological order inside each user (stable; ties keep file order)
    order = np.lexsort((t, u))
    u, i, r = u[order], i[order], r[order]
    del order, t

    counts = np.bincount(u, minlength=n_users)
    start = np.concatenate([[0], np.cumsum(counts)])[:-1]
    pos = (np.arange(len(u), dtype=np.int64) - start[u]).astype(np.int32)
    cut = np.floor(counts * train_frac).astype(np.int64)
    cut = np.maximum(cut, 1)
    cut = np.minimum(cut, counts - 1)
    small = counts < config.MIN_USER_RATINGS_FOR_SPLIT
    cut = np.where(small, counts, cut)  # tiny users stay entirely in train (none after filtering)
    is_train = pos < cut[u]

    tr_u, tr_i, tr_r, tr_pos = u[is_train], i[is_train], r[is_train], pos[is_train]
    te_u, te_i, te_r = u[~is_train], i[~is_train], r[~is_train]
    del u, i, r, pos, is_train

    item_train_count = np.bincount(tr_i, minlength=n_items)
    warm = item_train_count[te_i] > 0
    stats.update(
        train_rows=int(len(tr_u)),
        test_rows_raw=int(len(te_u)),
        test_rows_warm=int(warm.sum()),
        test_rows_dropped_cold_item=int((~warm).sum()),
        train_users=int(len(np.unique(tr_u))),
        train_items=int((item_train_count > 0).sum()),
    )
    te_u, te_i, te_r = te_u[warm], te_i[warm], te_r[warm]
    test_counts = np.bincount(te_u, minlength=n_users)
    test_ptr = np.concatenate([[0], np.cumsum(test_counts)]).astype(np.int64)
    stats["test_users_warm"] = int((test_counts > 0).sum())
    stats["split"] = f"per-user temporal {train_frac:.0%}/{1 - train_frac:.0%}"
    _log(
        f"split: train {len(tr_u):,}, warm test {len(te_u):,} rows, "
        f"{stats['test_users_warm']:,} test users ({time.time() - t0:.0f}s total)"
    )
    return FullData(
        n_users=n_users,
        n_items=n_items,
        item_ids=item_ids.astype(np.int32),
        train_u=tr_u,
        train_i=tr_i,
        train_r=tr_r,
        train_pos=tr_pos,
        train_counts=np.bincount(tr_u, minlength=n_users),
        test_u=te_u,
        test_i=te_i,
        test_r=te_r,
        test_ptr=test_ptr,
        stats=stats,
    )


def subsample_train(
    data: FullData, fraction: float, mode: str = "first", seed: int = config.RANDOM_SEED
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x% of every user's chronological train rows (>= 1 row each); row order stays user-sorted.

    mode: "first"  oldest x% (legacy: leaves a time gap before the test items)
          "last"   most recent x%
          "random" random x%
    """
    if fraction >= 1.0:
        return data.train_u, data.train_i, data.train_r
    n_keep = np.maximum(1, np.floor(data.train_counts * fraction).astype(np.int64))
    if mode == "first":
        mask = data.train_pos < n_keep[data.train_u]
    elif mode == "last":
        mask = data.train_pos >= (data.train_counts - n_keep)[data.train_u]
    elif mode == "random":
        key = np.random.default_rng(seed).random(len(data.train_u))
        order = np.lexsort((key, data.train_u))
        start = (np.cumsum(data.train_counts) - data.train_counts)[data.train_u[order]]
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(len(order)) - start
        mask = rank < n_keep[data.train_u]
    else:
        raise ValueError(mode)
    return data.train_u[mask], data.train_i[mask], data.train_r[mask]


def to_csr(u: np.ndarray, i: np.ndarray, r: np.ndarray, n_users: int, n_items: int) -> csr_matrix:
    """User x item CSR (float32 / int32 indices) from user-sorted arrays; column indices sorted."""
    counts = np.bincount(u, minlength=n_users)
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    m = csr_matrix((r.copy(), i.copy(), indptr), shape=(n_users, n_items))
    m.sort_indices()
    return m


def load_content_table(raw_dir: Path | None = None) -> pd.DataFrame:
    """movieId -> text (genres + overview + keywords + cast + director), using the FULL links.csv.

    Built BEFORE ratings are loaded (the JSON parsing of credits.csv is the memory-hungry part)
    and cached under data/processed/full/.
    """
    raw_dir = raw_dir or config.DATA_RAW
    cache = config.DATA_PROCESSED / "full" / "movies_content_full.csv"
    if cache.exists():
        return pd.read_csv(cache)
    from src.data.preprocess import build_movie_content_table

    table = build_movie_content_table(links_path=raw_dir / "links.csv")[["movieId", "text"]]
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache, index=False)
    return table


def make_validation(data: FullData, n_users: int | None, seed: int = config.RANDOM_SEED, frac: float = 0.8) -> FullData:
    """Validation world for tuning, built ONLY from data.train: optionally a random user subsample,
    then per-user temporal 80/20 inside train (first 80% = val-train, last 20% = val-target).
    Users are re-indexed (compact); the item index space is unchanged."""
    users = np.flatnonzero(data.train_counts >= 5)
    if n_users is not None and len(users) > n_users:
        users = np.sort(np.random.default_rng(seed).choice(users, size=n_users, replace=False))
    remap = np.full(data.n_users, -1, dtype=np.int64)
    remap[users] = np.arange(len(users))
    m = remap[data.train_u] >= 0
    u = remap[data.train_u[m]].astype(np.int32)
    i, r, pos = data.train_i[m], data.train_r[m], data.train_pos[m]
    nu = len(users)
    counts = np.bincount(u, minlength=nu)
    cut = np.minimum(np.maximum(np.floor(counts * frac).astype(np.int64), 1), counts - 1)
    is_tr = pos < cut[u]
    tr_u, tr_i, tr_r, tr_pos = u[is_tr], i[is_tr], r[is_tr], pos[is_tr]
    te_u, te_i, te_r = u[~is_tr], i[~is_tr], r[~is_tr]
    warm = np.bincount(tr_i, minlength=data.n_items)[te_i] > 0
    te_u, te_i, te_r = te_u[warm], te_i[warm], te_r[warm]
    te_counts = np.bincount(te_u, minlength=nu)
    return FullData(
        n_users=nu,
        n_items=data.n_items,
        item_ids=data.item_ids,
        train_u=tr_u,
        train_i=tr_i,
        train_r=tr_r,
        train_pos=tr_pos,
        train_counts=np.bincount(tr_u, minlength=nu),
        test_u=te_u,
        test_i=te_i,
        test_r=te_r,
        test_ptr=np.concatenate([[0], np.cumsum(te_counts)]).astype(np.int64),
        stats={"validation_users": int(nu), "val_train_rows": int(len(tr_u)), "val_test_rows": int(len(te_u))},
    )
