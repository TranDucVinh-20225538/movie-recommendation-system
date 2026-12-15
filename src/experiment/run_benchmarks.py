"""Paper-comparable benchmarks (new, separate from Exp1/Exp2).

  python -m src.experiment.run_benchmarks                 # parts a b c, results -> results/bench/
  python -m src.experiment.run_benchmarks --parts a       # only part a
  python -m src.experiment.run_benchmarks --tune          # (re)tune and save results/tuned_params_bench.json

a) ratings_small, random 5-fold CV, RMSE/MAE  (vs. Surprise-SVD numbers in public Kaggle notebooks)
b) FULL ratings.csv, random 90:10 split, RMSE (vs. Rendle et al. 2019, ML-10M, random 90:10)
c) FULL ratings.csv, strong generalization Top-K protocol of Liang et al. 2018 (Mult-VAE) / Steck 2019 (EASE):
   ratings >= 4 binarized, users with >= 5 positives, 10k validation + 10k test held-out users, fold-in on
   80% of a test user's items, Recall@20, Recall@50, NDCG@100 with min(k, |held-out|) normalization.

Datasets differ from the papers (ours: MovieLens-derived ~26M ratings, theirs ML-10M / ML-20M), so the
published numbers are context, not a like-for-like leaderboard. Tuning happens on validation data only
(and is cached in results/tuned_params_bench.json so a re-run does not tune again).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    from src import config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parts", nargs="+", choices=("a", "b", "c"), default=["a", "b", "c"])
    p.add_argument("--raw-dir", default=str(config.DATA_RAW))
    p.add_argument("--out", default=str(config.RESULTS_DIR / "bench"))
    p.add_argument("--threads", type=int, default=config.FULL_THREADS)
    p.add_argument("--tune", action="store_true", help="ignore cached tuned params and tune again (slow)")
    p.add_argument("--params", default=str(config.RESULTS_DIR / "tuned_params_bench.json"))
    p.add_argument("--user-frac", type=float, default=None, help="SMOKE TEST: random fraction of users for parts b/c")
    p.add_argument("--exp1-out", default=str(config.FULL_RESULTS_DIR), help="where part c also writes the Exp1 Top-K table (strong generalization)")
    p.add_argument("--svdpp", action="store_true", help="part a: also run Surprise SVD++ (slow, needs scikit-surprise)")
    p.add_argument("--no-surprise", action="store_true", help="part a: skip Surprise even if installed")
    p.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = str(max(1, args.threads))
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=args.threads):
        run(args)


# --------------------------------------------------------------------------------------- helpers
SOURCES = {
    "kaggle_rounakbanik": "https://www.kaggle.com/code/rounakbanik/movie-recommender-systems",
    "rendle2019": "https://arxiv.org/abs/1905.01395",
    "ease": "https://arxiv.org/abs/1905.03375",
    "multvae": "https://arxiv.org/abs/1802.05814",
    "ials_revisit": "https://arxiv.org/abs/2110.14037",
    "recvae": "https://arxiv.org/abs/1912.11160",
}


def md_table(headers, rows) -> str:
    def f(v):
        return f"{v:.4f}" if isinstance(v, float) else ("" if v is None else str(v))

    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def load_params(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save_params(path: Path, params: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(params, indent=2))


def run(args) -> None:
    from src.full.pipeline import log

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params_path = Path(args.params)
    params = load_params(params_path)
    if args.tune:
        for part in args.parts:
            params.pop(part, None)  # re-tune only the selected parts
    log(f"benchmarks parts={args.parts} threads={args.threads} cached-params={'yes' if params else 'no'}")
    for part in args.parts:
        fn = {"a": part_a, "b": part_b, "c": part_c}[part]
        t0 = time.time()
        fn(args, out, params, log)
        save_params(params_path, params)
        log(f"part {part} finished in {time.time() - t0:.0f}s")
    from src.full.pipeline import peak_rss_mb

    log(f"benchmarks done, peak RSS {peak_rss_mb():.0f} MB; results in {out}")


# --------------------------------------------------------------------------------------- part a
def part_a(args, out: Path, params: dict, log) -> None:
    import numpy as np
    import pandas as pd

    from src.full import models as M

    df = pd.read_csv(Path(args.raw_dir) / "ratings_small.csv", usecols=["userId", "movieId", "rating"])
    u = pd.factorize(df["userId"])[0].astype(np.int32)
    i = pd.factorize(df["movieId"])[0].astype(np.int32)
    r = df["rating"].to_numpy(np.float32)
    nu, ni = int(u.max()) + 1, int(i.max()) + 1
    fold = np.random.default_rng(args.seed).permutation(len(r)) % 5
    log(f"[a] ratings_small: {len(r):,} ratings, {nu} users, {ni} movies, random 5-fold CV")

    def rm(y, p):
        e = p.astype(np.float64) - y
        return float(np.sqrt(np.mean(e * e))), float(np.mean(np.abs(e)))

    res: dict[str, list] = {"GlobalMean": [], "UserItemBias": [], "SVD (ours, numba; Surprise-default settings)": []}
    for f in range(5):
        tr, te = fold != f, fold == f
        res["GlobalMean"].append(rm(r[te], M.GlobalMean().fit(r[tr]).predict(u[te], i[te])))
        res["UserItemBias"].append(rm(r[te], M.UserItemBias().fit(u[tr], i[tr], r[tr], nu, ni).predict(u[te], i[te])))
        # Surprise SVD defaults: 100 factors, 20 epochs, lr 0.005, reg 0.02, N(0, 0.1) init, no lr decay
        mf = M.BiasedMF(100, n_epochs=20, lr=0.005, reg=0.02, lr_decay=1.0, log=lambda s: None).fit(u[tr], i[tr], r[tr], nu, ni)
        res["SVD (ours, numba; Surprise-default settings)"].append(rm(r[te], mf.predict(u[te], i[te])))
        log(f"[a] fold {f + 1}/5 done")

    surprise_note = ""
    if not args.no_surprise:
        try:
            from surprise import SVD, Dataset, Reader, SVDpp
            from surprise.model_selection import KFold, cross_validate

            data = Dataset.load_from_df(df[["userId", "movieId", "rating"]], Reader(rating_scale=(0.5, 5)))
            algos = [("scikit-surprise SVD (defaults)", SVD())]
            if args.svdpp:
                algos.append(("scikit-surprise SVD++ (defaults)", SVDpp()))
            for name, algo in algos:
                t0 = time.time()
                cv = cross_validate(algo, data, measures=["RMSE", "MAE"], cv=KFold(5, random_state=args.seed), verbose=False)
                res[name] = list(zip(cv["test_rmse"], cv["test_mae"]))
                log(f"[a] {name}: RMSE {np.mean(cv['test_rmse']):.4f} ({time.time() - t0:.0f}s)")
        except ImportError:
            surprise_note = "scikit-surprise is not installed here; Surprise rows skipped (pip install scikit-surprise)."

    rows = []
    for name, vals in res.items():
        v = np.array(vals)
        rows.append([name, float(v[:, 0].mean()), float(v[:, 0].std()), float(v[:, 1].mean()), float(v[:, 1].std())])
    ref = [
        ["PUBLISHED: Surprise SVD, rounakbanik Kaggle notebook (ratings_small, 5-fold)", 0.8963, None, None, None],
        ["PUBLISHED: Surprise SVD, ibtesama Kaggle notebook (ratings_small, 5-fold)", 0.8976, None, None, None],
    ]
    md = "# Benchmark A — ratings_small, random 5-fold CV\n\n"
    md += md_table(["method", "RMSE (mean)", "RMSE (std)", "MAE (mean)", "MAE (std)"], rows + ref)
    md += (
        "\nSame data file as the notebooks (`ratings_small.csv`, 100,004 ratings), random 5-fold CV. Published values are copied from the "
        "notebooks' printed output (sources: " + SOURCES["kaggle_rounakbanik"] + " and the ibtesama notebook); "
        "they use the Surprise library's own folds, ours use a seeded random 5-fold split, so equal numbers are not expected to the last digit.\n"
    )
    if surprise_note:
        md += "\n" + surprise_note + "\n"
    (out / "bench_a_ratings_small_cv.md").write_text(md)
    (out / "bench_a_ratings_small_cv.json").write_text(json.dumps({k: v for k, v in res.items()}, indent=1))
    log("[a] wrote bench_a_ratings_small_cv.md\n" + md)


# --------------------------------------------------------------------------------------- part b
def part_b(args, out: Path, params: dict, log) -> None:
    import numpy as np

    from src.full import models as M
    from src.full.data import read_ratings

    u, i, r, _t, raw = read_ratings(Path(args.raw_dir) / "ratings.csv", user_frac=args.user_frac, seed=args.seed)
    _, u = np.unique(u, return_inverse=True)
    _, i = np.unique(i, return_inverse=True)
    u, i = u.astype(np.int32), i.astype(np.int32)
    nu, ni = int(u.max()) + 1, int(i.max()) + 1
    n = len(r)
    log(f"[b] full ratings: {n:,} ratings, {nu:,} users, {ni:,} movies; random 90:10 split (no filtering)")
    rng = np.random.default_rng(args.seed)
    split = rng.random(n)
    te = split < 0.10
    va = (split >= 0.10) & (split < 0.15)  # 5% validation carved out of the 90% train part
    tr_small = split >= 0.15
    tr_full = ~te
    del split

    def rm(mask, model):
        e = model.predict(u[mask], i[mask]).astype(np.float64) - r[mask]
        return float(np.sqrt(np.mean(e * e))), float(np.mean(np.abs(e)))

    pb = params.setdefault("b", {})
    dims = (64, 128)
    reg_grid = {64: (0.005, 0.01, 0.02), 128: (0.01, 0.02, 0.04)}
    for d in dims:
        key = f"reg_{d}"
        if key in pb:
            continue
        best = None
        for reg in reg_grid[d]:
            t0 = time.time()
            mf = M.BiasedMF(d, reg=reg, log=lambda s: None).fit(u[tr_small], i[tr_small], r[tr_small], nu, ni)
            rmse = rm(va, mf)[0]
            log(f"[b] tune dim={d} reg={reg}: val RMSE {rmse:.4f} ({time.time() - t0:.0f}s)")
            if best is None or rmse < best[0]:
                best = (rmse, reg)
            del mf
            gc.collect()
        pb[key] = best[1]
        pb[f"val_rmse_{d}"] = best[0]

    rows = []
    gm = M.GlobalMean().fit(r[tr_full])
    rows.append(["GlobalMean", *rm(te, gm), None, None])
    t0 = time.time()
    bias = M.UserItemBias().fit(u[tr_full], i[tr_full], r[tr_full], nu, ni)
    rows.append(["UserItemBias", *rm(te, bias), round(time.time() - t0, 1), None])
    for d in dims:
        t0 = time.time()
        mf = M.BiasedMF(d, reg=pb[f"reg_{d}"], log=log).fit(u[tr_full], i[tr_full], r[tr_full], nu, ni)
        rows.append([f"SVD / biased MF (numba SGD), {d} factors, reg {pb[f'reg_{d}']}", *rm(te, mf), round(time.time() - t0, 1), None])
        log(f"[b] SVD {d}: RMSE {rows[-1][1]:.4f}")
        del mf
        gc.collect()
    # data-size effect (Exp2, paper protocol): random x% of the training ratings, same 10% test set
    key = np.random.default_rng(args.seed + 1).random(n)
    scal = []
    for frac in (0.10, 0.25, 0.50, 1.00):
        sub = tr_full if frac >= 1.0 else (tr_full & (key < frac))
        t0 = time.time()
        bm = M.UserItemBias().fit(u[sub], i[sub], r[sub], nu, ni)
        b_rmse, b_mae = rm(te, bm)
        t0 = time.time()
        mf = M.BiasedMF(64, reg=pb["reg_64"], log=lambda s: None).fit(u[sub], i[sub], r[sub], nu, ni)
        sec = time.time() - t0
        s_rmse, s_mae = rm(te, mf)
        scal.append([f"{int(frac * 100)}%", int(sub.sum()), b_rmse, b_mae, s_rmse, s_mae, round(sec, 1)])
        log(f"[b] scaling {frac:.0%}: bias RMSE {b_rmse:.4f}, SVD64 RMSE {s_rmse:.4f} ({sec:.0f}s)")
        del mf, sub
        gc.collect()
    md_s = "# Benchmark B2 — data-size effect (random x% of training ratings, same 10% test set)\n\n"
    md_s += md_table(["train ratings", "n", "UserItemBias RMSE", "UserItemBias MAE", "SVD-64 RMSE", "SVD-64 MAE", "SVD train s"], scal)
    (out / "bench_b2_scaling_rmse.md").write_text(md_s)
    ref = [
        ["PUBLISHED: SGD MF (Rendle et al. 2019, ML-10M, 90:10)", 0.7720, None, None, "ML-10M"],
        ["PUBLISHED: Bayesian MF (Rendle et al. 2019, ML-10M, 90:10)", 0.7633, None, None, "ML-10M"],
        ["PUBLISHED: best result reported there (ML-10M, 90:10)", 0.7485, None, None, "ML-10M"],
    ]
    md = "# Benchmark B — full ratings, random 90:10 split, RMSE\n\n"
    md += md_table(["method", "RMSE", "MAE", "train s", "dataset"], [[a, b, c, d, e or "ours (~26M ML)"] for a, b, c, d, e in rows + ref])
    md += (
        f"\nOurs: {n:,} ratings, {nu:,} users, {ni:,} movies, all of them (no filtering), random 90:10 split, "
        f"seed {args.seed}; regularization picked on a 5% validation slice of the training part.\n"
        f"Published: Rendle et al., 'On the Difficulty of Evaluating Baselines' ({SOURCES['rendle2019']}) on MovieLens 10M with the same "
        "random 90:10 protocol. **Different dataset** (ML-10M has 10M ratings, ours ~26M with more sparse users/items), "
        "so the comparison is indicative only; their baselines were also tuned far more heavily than our short grid.\n"
    )
    (out / "bench_b_random_split_rmse.md").write_text(md)
    log("[b] wrote bench_b_random_split_rmse.md\n" + md)


# --------------------------------------------------------------------------------------- part c
def liang_metrics(rec, heldout):
    """Recall@20, Recall@50 (min(k,|H|) denominator) and NDCG@100 exactly as in Liang et al. 2018."""
    import numpy as np

    nh_all = np.diff(heldout.indptr)
    keep = nh_all > 0  # users without any held-out item (too few in-vocab items) cannot be scored
    rec, heldout, nh = rec[keep], heldout[keep], nh_all[keep]
    n, kmax = rec.shape
    rows = np.repeat(np.arange(n), kmax)
    cols = rec.ravel()
    valid = cols >= 0
    hits = np.zeros(n * kmax, dtype=bool)
    hits[valid] = np.asarray(heldout[rows[valid], cols[valid]]).ravel() > 0
    hits = hits.reshape(n, kmax)
    disc = 1.0 / np.log2(np.arange(kmax) + 2)
    out = {}
    for k in (20, 50):
        out[f"Recall@{k}"] = float((hits[:, :k].sum(1) / np.minimum(k, nh)).mean())
    # proposal metrics (K = 5, 10, 20): Precision = hits/K, Recall = hits/|target|, NDCG with ideal DCG over min(K,|target|)
    ideal_cum = np.cumsum(disc)
    for k in (5, 10, 20):
        h = hits[:, :k]
        nhit = h.sum(1)
        out[f"P@{k}"] = float((nhit / k).mean())
        out[f"R@{k}"] = float((nhit / nh).mean())
        out[f"NDCG@{k}"] = float(((h * disc[:k]).sum(1) / ideal_cum[np.minimum(nh, k) - 1]).mean())
    out["n_eval_users"] = int(n)
    dcg = (hits[:, :100] * disc[:100]).sum(1)
    idcg = np.cumsum(disc[:100])[np.minimum(nh, 100) - 1]
    out["NDCG@100"] = float((dcg / idcg).mean())
    return out


def part_c(args, out: Path, params: dict, log) -> None:
    import numpy as np
    from scipy.sparse import csr_matrix

    from src.full import models as M
    from src.full import models_extra as X
    from src.full.data import read_ratings

    u, i, r, _t, raw = read_ratings(Path(args.raw_dir) / "ratings.csv", user_frac=args.user_frac, seed=args.seed)
    pos = r >= 4.0
    u, i = u[pos], i[pos]
    del r, _t
    _, u = np.unique(u, return_inverse=True)
    u = u.astype(np.int32)
    cnt = np.bincount(u)
    keep = cnt[u] >= 5
    u, i = u[keep], i[keep]
    _, u = np.unique(u, return_inverse=True)
    u = u.astype(np.int32)
    nu = int(u.max()) + 1
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(nu)
    n_hold = min(10_000, nu // 5)
    val_users, test_users, train_users = perm[:n_hold], perm[n_hold : 2 * n_hold], perm[2 * n_hold :]
    role = np.zeros(nu, dtype=np.int8)  # 0 train, 1 val, 2 test
    role[val_users], role[test_users] = 1, 2

    # item vocabulary: items seen by TRAIN users, >= 20 positives, at most 17,000 (Gram must fit RAM)
    tr_mask = role[u] == 0
    icount = np.bincount(i[tr_mask])
    order = np.argsort(-icount, kind="stable")
    vocab = order[(icount[order] >= 20)][:17_000]
    vmap = np.full(int(i.max()) + 1, -1, dtype=np.int64)
    vmap[vocab] = np.arange(len(vocab))
    V = len(vocab)
    ii = vmap[i]
    ok = ii >= 0
    u, ii, role_row = u[ok], ii[ok].astype(np.int32), role[u[ok]]
    log(f"[c] positives(>=4): {int(ok.sum()):,} interactions, {nu:,} users (>=5 positives), {V:,} items in vocab; "
        f"train/val/test users {len(train_users):,}/{len(val_users):,}/{len(test_users):,}")

    def user_matrix(users: np.ndarray, rows_mask: np.ndarray | None = None):
        remap = np.full(nu, -1, dtype=np.int64)
        remap[users] = np.arange(len(users))
        m = remap[u] >= 0
        if rows_mask is not None:
            m &= rows_mask
        uu, it = remap[u[m]], ii[m]
        mat = csr_matrix((np.ones(len(uu), dtype=np.float32), (uu, it)), shape=(len(users), V))
        mat.sum_duplicates()
        return mat

    train = user_matrix(np.sort(train_users))
    train.data[:] = 1.0

    def fold_split(users: np.ndarray):
        """Liang: per user, random 20% of items held out, the rest is the fold-in history."""
        users = np.sort(users)
        remap = np.full(nu, -1, dtype=np.int64)
        remap[users] = np.arange(len(users))
        m = remap[u] >= 0
        uu, it = remap[u[m]], ii[m]
        order = np.lexsort((rng.random(len(uu)), uu))
        uu, it = uu[order], it[order]
        counts = np.bincount(uu, minlength=len(users))
        start = np.cumsum(counts) - counts
        rank = np.arange(len(uu)) - start[uu]
        held = rank < np.floor(0.2 * counts).astype(np.int64)[uu]
        def mat(sel):
            mm = csr_matrix((np.ones(sel.sum(), dtype=np.float32), (uu[sel], it[sel])), shape=(len(users), V))
            return mm
        return mat(~held), mat(held)

    val_in, val_out = fold_split(val_users)
    test_in, test_out = fold_split(test_users)
    log(f"[c] train nnz {train.nnz:,}; val users {val_in.shape[0]:,} (held-out items avg {val_out.nnz / val_in.shape[0]:.1f}); test {test_in.shape[0]:,}")

    pc = params.setdefault("c", {})
    results: dict[str, dict] = {}
    timing: dict[str, float] = {}

    def score(name, model_rec, rows_in, rows_out):
        return liang_metrics(model_rec(rows_in), rows_out)

    # ---- Popular
    pop = M.Popular().fit(train.indices, V)
    results["Popular"] = liang_metrics(pop.recommend(np.arange(test_in.shape[0]), test_in, 100), test_out)
    log(f"[c] Popular {results['Popular']}")

    # ---- Gram (binary) shared by EASE and item-kNN
    t0 = time.time()
    G = X.gram_sparse(train, log=log)
    timing["gram"] = time.time() - t0
    log(f"[c] gram {time.time() - t0:.0f}s")

    # ---- ItemKNN (cosine, all items), k tuned on validation users
    if "itemknn_k" not in pc:
        best = None
        for k in (100, 500, None):
            kn = X.ItemKNNGram(k).fit_gram(G)
            s = liang_metrics(kn.recommend(val_in, 100), val_out)["NDCG@100"]
            log(f"[c] tune ItemKNN k={k}: val NDCG@100 {s:.4f}")
            if best is None or s > best[0]:
                best = (s, k)
            del kn
            gc.collect()
        pc["itemknn_k"] = best[1]
    t0 = time.time()
    kn = X.ItemKNNGram(pc["itemknn_k"]).fit_gram(G)
    timing["ItemKNN"] = time.time() - t0
    results["ItemKNN (cosine, all items)"] = liang_metrics(kn.recommend(test_in, 100), test_out)
    del kn
    gc.collect()

    # ---- EASE, lambda tuned on validation users
    if "ease_lambda" not in pc:
        best = None
        for lam in (200.0, 500.0, 1000.0, 3000.0):
            t0 = time.time()
            e = X.EASE(lam).fit_gram(G)
            s = liang_metrics(e.recommend(val_in, 100), val_out)["NDCG@100"]
            log(f"[c] tune EASE lambda={lam}: val NDCG@100 {s:.4f} ({time.time() - t0:.0f}s)")
            if best is None or s > best[0]:
                best = (s, lam)
            del e
            gc.collect()
        pc["ease_lambda"] = best[1]
    t0 = time.time()
    e = X.EASE(pc["ease_lambda"]).fit_gram(G, copy=False)
    timing["EASE"] = time.time() - t0 + timing["gram"]
    del G
    results[f"EASE (lambda={pc['ease_lambda']})"] = liang_metrics(e.recommend(test_in, 100), test_out)
    del e
    gc.collect()
    log(f"[c] EASE {list(results.values())[-1]}")

    # ---- ALS (implicit), tuned on validation users: binary confidence 1 + alpha
    if "als" not in pc:
        best = None
        grid = [(f, a_, 0.1) for f in (128, 256) for a_ in (5.0, 20.0, 60.0)]
        for f, a_, reg in grid:
            t0 = time.time()
            m = M.ImplicitALSFull(f, reg, 15, a_, args.threads, conf="binary").fit(train)
            s = liang_metrics(m.recommend_foldin(val_in, 100), val_out)["NDCG@100"]
            log(f"[c] tune ALS f={f} alpha={a_} reg={reg}: val NDCG@100 {s:.4f} ({time.time() - t0:.0f}s)")
            if best is None or s > best[0]:
                best = (s, dict(factors=f, alpha=a_, reg=reg, iterations=15))
            del m
            gc.collect()
        a_ = best[1]["alpha"]
        for f in (128, 256):  # stronger regularization, esp. for larger embeddings
            for reg in (1.0, 10.0):
                m = M.ImplicitALSFull(f, reg, 15, a_, args.threads, conf="binary").fit(train)
                s = liang_metrics(m.recommend_foldin(val_in, 100), val_out)["NDCG@100"]
                log(f"[c] tune ALS f={f} alpha={a_} reg={reg}: val NDCG@100 {s:.4f}")
                if s > best[0]:
                    best = (s, dict(factors=f, alpha=a_, reg=reg, iterations=15))
                del m
                gc.collect()
        pc["als"] = best[1]
    pa = pc["als"]
    t0 = time.time()
    m = M.ImplicitALSFull(pa["factors"], pa["reg"], max(pa["iterations"], 20), pa["alpha"], args.threads, conf="binary").fit(train)
    timing["ALS"] = time.time() - t0
    results[f"ALS / iALS (implicit, f={pa['factors']}, alpha={pa['alpha']}, reg={pa['reg']})"] = liang_metrics(m.recommend_foldin(test_in, 100), test_out)
    del m
    gc.collect()

    # ---- Content TF-IDF (movie text via links.csv); profile = mean TF-IDF of the fold-in items
    try:
        from src.full.data import load_content_table

        ct = load_content_table(Path(args.raw_dir))
        text_by_movie = dict(zip(ct["movieId"].astype(int), ct["text"].fillna("").astype(str)))
        item_text = [text_by_movie.get(int(mv), "") for mv in vocab]
        t0 = time.time()
        cb = M.ContentTFIDF().fit(item_text)
        timing["ContentTFIDF"] = time.time() - t0
        results["Content TF-IDF (genres, overview, keywords, cast, director)"] = liang_metrics(cb.recommend_rows(test_in, 100), test_out)
        del cb
    except Exception as exc:  # content files missing -> keep the rest
        log(f"[c] content-based skipped: {exc!r}")

    # ---- data-size effect (Exp2, paper protocol): random x% of the TRAINING USERS, same test users
    sc_rows = []
    sub_rng = np.random.default_rng(args.seed + 2)
    user_order = sub_rng.permutation(train.shape[0])
    for frac in (0.10, 0.25, 0.50, 1.00):
        idx = np.sort(user_order[: int(train.shape[0] * frac)])
        sub = train[idx]
        row = {"frac": f"{int(frac * 100)}%", "train_users": int(len(idx)), "nnz": int(sub.nnz)}
        t0 = time.time()
        pop_s = M.Popular().fit(sub.indices, V)
        row["Popular"] = liang_metrics(pop_s.recommend(np.arange(test_in.shape[0]), test_in, 100), test_out)["NDCG@100"]
        t0 = time.time()
        m = M.ImplicitALSFull(pa["factors"], pa["reg"], max(pa["iterations"], 20), pa["alpha"], args.threads, conf="binary").fit(sub)
        row["ALS_s"] = round(time.time() - t0, 1)
        row["ALS"] = liang_metrics(m.recommend_foldin(test_in, 100), test_out)["NDCG@100"]
        del m
        t0 = time.time()
        Gs = X.gram_sparse(sub)
        e = X.EASE(pc["ease_lambda"]).fit_gram(Gs, copy=False)
        del Gs
        row["EASE_s"] = round(time.time() - t0, 1)
        row["EASE"] = liang_metrics(e.recommend(test_in, 100), test_out)["NDCG@100"]
        del e, sub
        gc.collect()
        sc_rows.append(row)
        log(f"[c] scaling {row}")
    md_sc = "# Benchmark C2 — data-size effect, strong generalization (NDCG@100 vs. fraction of training users)\n\n"
    md_sc += md_table(
        ["train users", "#users", "#interactions", "Popular", "ALS (tuned)", "EASE", "ALS train s", "EASE train s (incl. Gram)"],
        [[r_["frac"], r_["train_users"], r_["nnz"], r_["Popular"], r_["ALS"], r_["EASE"], r_["ALS_s"], r_["EASE_s"]] for r_ in sc_rows],
    )
    md_sc += "\nSame validation-tuned hyper-parameters at every size; the same 10,000 held-out test users; item vocabulary fixed.\n"
    (out / "bench_c2_scaling.md").write_text(md_sc)

    published = [
        ["PUBLISHED Popularity (EASE/Mult-VAE protocol, ML-20M)", 0.162, None, 0.191],
        ["PUBLISHED EASE (Steck 2019, ML-20M)", 0.391, 0.521, 0.420],
        ["PUBLISHED Mult-VAE^PR (Liang 2018, ML-20M)", 0.395, 0.537, 0.426],
        ["PUBLISHED tuned iALS (Rendle et al. 2021, ML-20M)", 0.395, None, 0.425],
        ["PUBLISHED RecVAE (Shenbin 2020, ML-20M)", 0.414, 0.553, 0.442],
    ]
    rows = [[k, v["Recall@20"], v["Recall@50"], v["NDCG@100"]] for k, v in results.items()]
    # ---- Exp1 Top-K table (primary Top-K evaluation of the project = strong generalization)
    import pandas as pd

    tmap = {"Popular": 0.0, "ItemKNN": timing.get("ItemKNN", 0) + timing.get("gram", 0), "EASE": timing.get("EASE"), "ALS": timing.get("ALS"), "Content": timing.get("ContentTFIDF")}
    erows = []
    for name, v in results.items():
        ts = next((t for key, t in tmap.items() if name.startswith(key)), None)
        erows.append({"method": name, **v, "train_seconds": None if ts is None else round(ts, 1)})
    edf = pd.DataFrame(erows)
    e_out = Path(args.exp1_out)
    e_out.mkdir(parents=True, exist_ok=True)
    edf.to_csv(e_out / "exp1_topk_strong_results.csv", index=False)
    cols = ["method", "P@5", "R@5", "NDCG@5", "P@10", "R@10", "NDCG@10", "P@20", "R@20", "NDCG@20", "Recall@20", "Recall@50", "NDCG@100", "train_seconds", "n_eval_users"]
    emd = "## Exp1 Top-K — strong generalization (held-out users, random 80% fold-in / 20% target; Liang/Steck protocol)\n\n"
    emd += md_table([c.replace("Recall@20", "Recall@20 (Liang)").replace("Recall@50", "Recall@50 (Liang)") for c in cols], [[r_.get(c) if not (isinstance(r_.get(c), float) and r_.get(c) != r_.get(c)) else None for c in cols] for r_ in erows])
    emd += (
        f"\n{len(test_users):,} test users never seen in training ({len(val_users):,} validation users for tuning), "
        f"{V:,}-item vocabulary, ratings >= 4 binarized. P@K = hits/K, R@K = hits/|target|, NDCG@K ideal DCG over min(K,|target|) (proposal metrics); "
        "'Liang' columns use Recall normalized by min(k,|target|) and NDCG@100, as in the Mult-VAE/EASE papers. "
        f"Tuned parameters: {json.dumps(pc)}. Comparison with published numbers: results/bench/bench_c_strong_generalization.md\n"
    )
    (e_out / "exp1_topk_strong_results.md").write_text(emd)

    md = "# Benchmark C — strong-generalization Top-K (Liang et al. 2018 / Steck 2019 protocol)\n\n"
    md += md_table(["method", "Recall@20", "Recall@50", "NDCG@100"], rows + published)
    md += (
        "\n**Ours** (full `ratings.csv`, MovieLens-derived): ratings >= 4 binarized, users with >= 5 positives "
        f"({nu:,} users), {len(val_users):,} validation + {len(test_users):,} test users held out (never seen in training); each held-out user's "
        "items are split 80% fold-in / 20% target at random; items already in the fold-in are not recommended; "
        f"item vocabulary = {V:,} items with >= 20 positives among training users (capped at 17,000 so the EASE Gram matrix fits in RAM). "
        "Recall@k is normalized by min(k, |target|) and NDCG@100 uses the ideal DCG of min(100, |target|) items, as in Liang et al. "
        f"Hyper-parameters tuned on the validation users (see results/tuned_params_bench.json): {json.dumps(pc)}.\n\n"
        "**Published** rows are the numbers reported on **MovieLens-20M** (136k train users, 10k+10k held-out users, ~20k items) in: "
        f"EASE {SOURCES['ease']}; Mult-VAE {SOURCES['multvae']}; iALS {SOURCES['ials_revisit']}; RecVAE {SOURCES['recvae']}. "
        "Popularity is quoted from the same tables. **The datasets differ** (our file is a ~26M-rating MovieLens-derived dump with more, "
        "sparser users and items), so only the ordering of methods and rough magnitudes are comparable, not exact values. "
        "Mult-VAE and RecVAE are listed as published references only; we did not train them.\n"
    )
    (out / "bench_c_strong_generalization.md").write_text(md)
    (out / "bench_c_strong_generalization.json").write_text(json.dumps({"results": results, "train_seconds": timing, "params": pc}, indent=1))
    log("[c] wrote bench_c_strong_generalization.md\n" + md)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main()
