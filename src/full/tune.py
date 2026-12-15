"""Hyper-parameter tuning for the full-data methods on a VALIDATION world built from the train set only
(per-user last 20% of train = target, on a user subsample).  Writes results/tuned_params_full.json.

    python -m src.full.tune [--user-sample 30000] [--eval-users 5000]

Tuned: implicit ALS (factors, alpha, reg, iterations, confidence type), EASE lambda,
item-kNN neighbours, SVD ranking filter (min item count) + log-popularity blend.
Metric: NDCG@10 against each user's next (up to 10) val-target movies.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from src import config
from src.full import evaluate as ev
from src.full import models as M
from src.full import models_extra as X
from src.full.data import load_full_data, make_validation, to_csr


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(config.DATA_RAW))
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "tuned_params_full.json"))
    ap.add_argument("--user-sample", type=int, default=30000)
    ap.add_argument("--eval-users", type=int, default=5000)
    ap.add_argument("--threads", type=int, default=config.FULL_THREADS)
    ap.add_argument("--user-frac", type=float, default=None, help="smoke test: subsample ratings.csv users")
    a = ap.parse_args(argv)

    import os

    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = str(a.threads)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=a.threads):
        tune(a)


def tune(a) -> None:
    t00 = time.time()

    def log(msg):
        print(f"[tune {time.time() - t00:6.0f}s] {msg}", flush=True)

    data = load_full_data(Path(a.raw_dir) / "ratings.csv", user_frac=a.user_frac)
    val = make_validation(data, a.user_sample)
    del data
    gc.collect()
    users = ev.choose_eval_users(val, a.eval_users)
    gt, glen = ev.build_ground_truth(val, users)
    train = to_csr(val.train_u, val.train_i, val.train_r, val.n_users, val.n_items)
    binary = train.copy()
    binary.data[:] = 1.0
    item_count = np.bincount(val.train_i, minlength=val.n_items)
    log(f"validation world: {val.stats}, eval users {len(users)}")

    def ndcg10(rec):
        return ev.topk_metrics(rec, gt, glen)["NDCG@10"]

    best: dict = {"validation": {**val.stats, "eval_users": int(len(users))}, "val_ndcg@10": {}}
    pop = M.Popular().fit(val.train_i, val.n_items)
    best["val_ndcg@10"]["Popular"] = ndcg10(pop.recommend(users, train))
    log(f"Popular val NDCG@10 {best['val_ndcg@10']['Popular']:.4f}")

    # ---------------- ALS: staged coordinate search
    def als_score(f, alpha, reg, iters, conf):
        t0 = time.time()
        m = M.ImplicitALSFull(f, reg, iters, alpha, a.threads, conf=conf).fit(train)
        s = ndcg10(m.recommend(users))
        log(f"  ALS f={f} alpha={alpha} reg={reg} iters={iters} conf={conf}: NDCG@10 {s:.4f} ({time.time() - t0:.0f}s)")
        del m
        gc.collect()
        return s

    cfg = dict(f=64, alpha=12.0, reg=0.1, iters=15, conf="rating")
    score = als_score(**cfg)
    for f in (64, 128, 256):  # stage 1: factors x alpha (rating-weighted confidence)
        for alpha in (0.3, 1.0, 5.0, 12.0, 40.0):
            if (f, alpha) == (64, 12.0):
                continue
            s = als_score(f, alpha, cfg["reg"], cfg["iters"], "rating")
            if s > score:
                score, cfg = s, dict(f=f, alpha=alpha, reg=cfg["reg"], iters=cfg["iters"], conf="rating")
    for reg in (0.01, 1.0):  # stage 2
        s = als_score(cfg["f"], cfg["alpha"], reg, cfg["iters"], cfg["conf"])
        if s > score:
            score, cfg = s, {**cfg, "reg": reg}
    for conf in ("binary", "bm25"):  # stage 3: confidence type
        s = als_score(cfg["f"], cfg["alpha"], cfg["reg"], cfg["iters"], conf)
        if s > score:
            score, cfg = s, {**cfg, "conf": conf}
    s = als_score(cfg["f"], cfg["alpha"], cfg["reg"], 30, cfg["conf"])  # stage 4: iterations
    if s > score:
        score, cfg = s, {**cfg, "iters": 30}
    best["ALS"] = {"factors": cfg["f"], "alpha": cfg["alpha"], "reg": cfg["reg"], "iterations": cfg["iters"], "conf": cfg["conf"]}
    best["val_ndcg@10"]["ALS"] = score
    log(f"best ALS {best['ALS']} NDCG@10 {score:.4f}")

    # ---------------- EASE: lambda grid on the (binarized) validation-train Gram
    G = X.gram_sparse(binary, log=log)
    sc = {}
    for lam in (100.0, 200.0, 500.0, 1000.0, 3000.0, 10000.0):
        t0 = time.time()
        e = X.EASE(lam).fit_gram(G)
        sc[lam] = ndcg10(_rec_rows(e, binary, users))
        log(f"  EASE lambda={lam}: NDCG@10 {sc[lam]:.4f} ({time.time() - t0:.0f}s)")
        del e
        gc.collect()
    lam = max(sc, key=sc.get)
    best["EASE"] = {"lambda": lam}
    best["val_ndcg@10"]["EASE"] = sc[lam]
    del G
    gc.collect()

    # ---------------- item-kNN neighbours (Gram on rating-weighted matrix)
    G = X.gram_sparse(train, log=log)
    sk = {}
    for k in (50, 200, 1000, None):
        t0 = time.time()
        kn = X.ItemKNNGram(k).fit_gram(G)
        sk[k] = ndcg10(_rec_rows(kn, train, users))
        log(f"  ItemKNN k={k}: NDCG@10 {sk[k]:.4f} ({time.time() - t0:.0f}s)")
        del kn
        gc.collect()
    kbest = max(sk, key=sk.get)
    best["ItemKNN"] = {"k_neighbors": kbest}
    best["val_ndcg@10"]["ItemKNN_all_items"] = sk[kbest]
    del G
    gc.collect()

    # ---------------- SVD ranking filter / blend
    svd_cfg = json.loads((config.RESULTS_DIR / "tuned_params.json").read_text())
    svd = M.BiasedMF(int(svd_cfg["SVD_LATENT_DIM"]), n_epochs=config.FULL_SVD_EPOCHS, log=lambda s: None).fit(
        val.train_u, val.train_i, val.train_r, val.n_users, val.n_items
    )
    ss = {}
    for n in (0, 50, 100, 500, 1000):
        for beta in (0.0, 0.1, 0.3, 1.0):
            fn = X.svd_filtered_score_fn(svd, item_count, n, beta)
            ss[(n, beta)] = ndcg10(M.recommend_dense(fn, users, train))
            log(f"  SVD rank min_count={n} beta={beta}: NDCG@10 {ss[(n, beta)]:.4f}")
    n, beta = max(ss, key=ss.get)
    best["SVD_ranking"] = {"min_count": n, "beta": beta}
    best["val_ndcg@10"]["SVD_topk_filtered"] = ss[(n, beta)]
    best["val_ndcg@10"]["SVD_topk_unfiltered"] = ss[(0, 0.0)]

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(best, indent=2))
    log(f"saved {a.out}: {json.dumps(best)}")


def _rec_rows(model, rows, users, k=20):
    return model.recommend(rows[users], k)


if __name__ == "__main__":
    main()
