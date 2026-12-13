"""Exp1 / Exp2 on the full dataset. Methods run strictly one at a time; memory is released between
steps and partial results are written after every method (a crash keeps what is done)."""

from __future__ import annotations

import gc
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.full import evaluate as ev
from src.full import models as M
from src.full import models_extra as X
from src.full.data import FullData, load_content_table, load_full_data, subsample_train, to_csr

T_START = time.time()


def rss_mb() -> float:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except OSError:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
        return float(out.strip() or 0) / 1e3


def peak_rss_mb() -> float:
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 1e6 if platform.system() == "Darwin" else v / 1e3  # bytes on macOS, KiB on Linux


def log(msg: str) -> None:
    print(f"[{time.time() - T_START:7.0f}s | rss {rss_mb():6.0f} MB | peak {peak_rss_mb():6.0f} MB] {msg}", flush=True)


def load_tuned() -> dict:
    p = config.RESULTS_DIR / "tuned_params.json"
    tuned = json.loads(p.read_text()) if p.exists() else {}
    return {
        "svd_dim": int(tuned.get("SVD_LATENT_DIM", config.SVD_LATENT_DIM)),
        "als_dim": int(tuned.get("ALS_LATENT_DIM", config.ALS_LATENT_DIM)),
        "als_alpha": float(tuned.get("ALS_ALPHA", config.ALS_ALPHA)),
        "als_iters": int(tuned.get("ALS_ITERATIONS", config.ALS_ITERATIONS)),
        "als_reg": config.ALS_REG,
    }


class Recorder:
    """Collects result rows and rewrites CSV/markdown after every row."""

    def __init__(self, out: Path, name: str, title: str):
        self.out, self.name, self.title = out, name, title
        self.rows: list[dict] = []

    def add(self, row: dict) -> None:
        self.rows.append(row)
        df = pd.DataFrame(self.rows)
        df.to_csv(self.out / f"{self.name}_results.csv", index=False)
        cols = list(df.columns)
        lines = [f"## {self.title}", "", "| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, r in df.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if isinstance(v, float) and np.isnan(v):
                    cells.append("")
                elif isinstance(v, float) and (c.startswith("n_") or c in ("train_rows", "peak_rss_mb")):
                    cells.append(str(int(v)))
                elif isinstance(v, float):
                    cells.append(f"{v:.4f}" if c != "train_seconds" else f"{v:.1f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
        (self.out / f"{self.name}_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _row(method, task, train_s, extra: dict, **kw) -> dict:
    row = {"method": method, "task": task, **kw}
    row.update(extra)
    row["train_seconds"] = round(train_s, 1)
    row["peak_rss_mb"] = round(peak_rss_mb())
    return row


def run(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tuned = load_tuned()
    log(f"config: {vars(args)}")
    log(f"tuned params (from results/tuned_params.json): {tuned}")

    # 1. content table first (JSON parsing of credits.csv is the RAM-heavy part)
    item_text_df = None
    if getattr(args, "only", "all") == "new":
        args.exp = "1"  # new models only: Exp1 additions, no Exp2
    if not args.skip_content and args.exp in ("1", "both") and getattr(args, "only", "all") != "new":
        log("building movie content table (cached after first run)")
        item_text_df = load_content_table(Path(args.raw_dir))
        gc.collect()
        log(f"content table: {len(item_text_df):,} movies")

    # 2. ratings
    log("loading ratings")
    data = load_full_data(
        Path(args.raw_dir) / "ratings.csv",
        max_rows=args.max_rows,
        user_frac=args.user_frac,
        min_user=args.min_user,
        min_item=args.min_item,
    )
    gc.collect()
    eval_users = ev.choose_eval_users(data, args.topk_users)
    gt, glen = ev.build_ground_truth(data, eval_users)
    data.stats.update(
        topk_eval_users=int(len(eval_users)),
        topk_avg_gt_size=float(glen.mean()),
        topk_eval_seed=config.RANDOM_SEED,
        ground_truth_M=config.GROUND_TRUTH_M,
    )
    (out / "split_stats.json").write_text(json.dumps(data.stats, indent=2))
    log(f"stats: {json.dumps(data.stats)}")

    full_train = to_csr(data.train_u, data.train_i, data.train_r, data.n_users, data.n_items)
    exp1_cache: dict[str, dict] = {}

    if args.exp in ("1", "both"):
        exp1_cache = run_exp1(args, data, full_train, eval_users, gt, glen, item_text_df, tuned, out)
    if args.exp in ("2", "both"):
        run_exp2(args, data, full_train, eval_users, gt, glen, tuned, out, exp1_cache)

    meta = {
        "peak_rss_mb": round(peak_rss_mb()),
        "wall_seconds": round(time.time() - T_START),
        "platform": platform.platform(),
        "threads": args.threads,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"DONE. peak RSS {peak_rss_mb():.0f} MB, wall {time.time() - T_START:.0f}s. Results in {out}")


def _topk(name, rec, gt, glen):
    return ev.topk_metrics(rec, gt, glen)


def load_tuned_full() -> dict | None:
    p = config.RESULTS_DIR / "tuned_params_full.json"
    return json.loads(p.read_text()) if p.exists() else None


def _als_tuned(tf: dict, threads: int) -> "M.ImplicitALSFull":
    a = tf["ALS"]
    return M.ImplicitALSFull(a["factors"], a["reg"], a["iterations"], a["alpha"], threads, conf=a["conf"])


def run_exp1(args, data: FullData, train, eval_users, gt, glen, item_text_df, tuned, out: Path) -> dict:
    only_new = getattr(args, "only", "all") == "new"
    rec = Recorder(out, "exp1_new" if only_new else "exp1", "Exp1 (new models) — full dataset" if only_new else "Exp1 — full dataset, per-user temporal split")
    tuned_full = load_tuned_full()
    timings: dict[str, float] = {}
    cache: dict[str, dict] = {}
    n, u_tr, i_tr, r_tr = data.n_users, data.train_u, data.train_i, data.train_r
    tag = "exp1_new" if only_new else "exp1"

    def add(method, task, t_train, extra, **kw):
        row = _row(method, task, t_train, extra, **kw)
        timings[method] = row["train_seconds"]
        cache[method] = row
        rec.add(row)
        (out / f"{tag}_timings.json").write_text(json.dumps(timings, indent=2))
        log(f"{method}: " + ", ".join(f"{k}={v:.4f}" for k, v in extra.items() if isinstance(v, float) and k in ("RMSE", "MAE", "NDCG@10", "Precision@10")) + f" train {row['train_seconds']}s")

    if not only_new:
        log("Exp1: GlobalMean")
        t0 = time.time()
        gm = M.GlobalMean().fit(r_tr)
        add("GlobalMean", "rating", time.time() - t0, ev.rating_metrics(gm.predict, data))

        log("Exp1: UserItemBias")
        t0 = time.time()
        bias = M.UserItemBias().fit(u_tr, i_tr, r_tr, n, data.n_items)
        t = time.time() - t0
        add("UserItemBias", "rating", t, ev.rating_metrics(bias.predict, data))
        del bias

    log("Exp1: Popular")
    t0 = time.time()
    pop = M.Popular().fit(i_tr, data.n_items)
    t = time.time() - t0
    add("Popular", "topk", t, _topk("Popular", pop.recommend(eval_users, train), gt, glen))
    del pop
    gc.collect()

    if not args.skip_als and not only_new:
        log(f"Exp1: ALS (implicit) factors={tuned['als_dim']} alpha={tuned['als_alpha']} iters={tuned['als_iters']}")
        t0 = time.time()
        als = M.ImplicitALSFull(tuned["als_dim"], tuned["als_reg"], tuned["als_iters"], tuned["als_alpha"], args.threads).fit(train)
        t = time.time() - t0
        add("ALS", "topk", t, _topk("ALS", als.recommend(eval_users), gt, glen))
        del als
        gc.collect()

    if not args.skip_als and tuned_full is not None:
        log(f"Exp1: ALS_tuned {tuned_full['ALS']}")
        t0 = time.time()
        als = _als_tuned(tuned_full, args.threads).fit(train)
        t = time.time() - t0
        add("ALS_tuned", "topk", t, _topk("ALS_tuned", als.recommend(eval_users), gt, glen), note=json.dumps(tuned_full["ALS"]))
        del als
        gc.collect()

    if not args.skip_svd:
        log(f"Exp1: SVD (biased MF, numba SGD) factors={tuned['svd_dim']} epochs={args.svd_epochs}")
        t0 = time.time()
        svd = M.BiasedMF(tuned["svd_dim"], n_epochs=args.svd_epochs, log=log).fit(u_tr, i_tr, r_tr, n, data.n_items)
        t = time.time() - t0
        add("SVD", "rating", t, ev.rating_metrics(svd.predict, data))
        rec_svd = M.recommend_dense(svd.score_users, eval_users, train)
        add("SVD_topk", "topk", t, _topk("SVD_topk", rec_svd, gt, glen))
        if tuned_full is not None:
            sr = tuned_full["SVD_ranking"]
            fn = X.svd_filtered_score_fn(svd, np.bincount(i_tr, minlength=data.n_items), sr["min_count"], sr["beta"])
            rec_f = M.recommend_dense(fn, eval_users, train)
            add("SVD_topk_filtered", "topk", t, _topk("SVD_topk_filtered", rec_f, gt, glen), note=json.dumps(sr))
        del svd
        gc.collect()

    if tuned_full is not None and not args.skip_ease:
        lam = tuned_full["EASE"]["lambda"]
        log(f"Exp1: EASE lambda={lam} (Gram of binarized train, {data.n_items:,} items)")
        t0 = time.time()
        binary = train.copy()
        binary.data[:] = 1.0
        G = X.gram_sparse(binary, log=log)
        log("  gram done; inverting")
        ease = X.EASE(lam).fit_gram(G, copy=False)
        del G
        t = time.time() - t0
        add("EASE", "topk", t, _topk("EASE", ease.recommend(binary[eval_users], 20), gt, glen), note=f"lambda={lam}")
        del ease, binary
        gc.collect()

    if tuned_full is not None and not args.skip_itemknn:
        k = tuned_full["ItemKNN"]["k_neighbors"]
        log(f"Exp1: ItemKNN_all (all {data.n_items:,} items, k_neighbors={k})")
        t0 = time.time()
        G = X.gram_sparse(train, log=log)
        kn = X.ItemKNNGram(k).fit_gram(G, inplace=True)
        del G
        t = time.time() - t0
        add("ItemKNN_all_topk", "topk", t, _topk("ItemKNN_all", kn.recommend(train[eval_users], 20), gt, glen), note=f"k_neighbors={k}")
        del kn
        gc.collect()

    if not args.skip_itemknn and not only_new:
        log(f"Exp1: ItemKNN restricted to top {args.knn_items} popular items")
        t0 = time.time()
        iknn = M.ItemKNNTop(args.knn_items).fit(train)
        t = time.time() - t0
        add("ItemKNN_topk", "topk", t, _topk("ItemKNN", iknn.recommend(eval_users), gt, glen), note=f"top-{args.knn_items} items only")
        del iknn
        gc.collect()

    if item_text_df is not None and not only_new:
        log("Exp1: Content TF-IDF")
        text_by_movie = dict(zip(item_text_df["movieId"].astype(int), item_text_df["text"].fillna("").astype(str)))
        item_text = [text_by_movie.get(int(m), "") for m in data.item_ids]
        data.stats["items_with_content_text"] = int(sum(1 for t_ in item_text if t_))
        (out / "split_stats.json").write_text(json.dumps(data.stats, indent=2))
        t0 = time.time()
        cb = M.ContentTFIDF().fit(item_text)
        t = time.time() - t0
        add("ContentTFIDF", "topk", t, _topk("Content", cb.recommend(eval_users, train), gt, glen))
        del cb, item_text, text_by_movie
        gc.collect()

    p = out / f"{tag}_results.md"
    p.write_text(
        p.read_text()
        + "\nUser-kNN: skipped on the full dataset (dense user-user similarity does not fit in RAM).\n"
        + f"\nTop-K metrics: {len(eval_users):,} randomly sampled test users (seed {config.RANDOM_SEED}); "
        "ground truth = each user's first up-to-10 warm test movies. RMSE/MAE: all warm test rows.\n",
        encoding="utf-8",
    )
    return cache


def run_exp2(args, data: FullData, full_train, eval_users, gt, glen, tuned, out: Path, exp1_cache: dict) -> None:
    """Exp2 learning curves. Modes for choosing the x% of each user's train history:
    first  - oldest x%  (legacy; leaves a growing time gap before the test items -> pessimistic for ALS)
    last   - most recent x%  (realistic: recent behaviour is the best predictor of the next items)
    random - random x% of each user's train rows."""
    tuned_full = load_tuned_full()
    n = data.n_users
    frac1: dict[str, dict] = {}
    for mode in args.exp2_modes:
        name = "exp2" if mode == "first" else f"exp2_{mode}"
        rec = Recorder(out, name, f"Exp2 — full dataset, train subsample = {mode} x% of each user's train history")
        for frac in config.EXP2_TRAIN_FRACTIONS:
            u, i, r = subsample_train(data, frac, mode)
            train = full_train if frac >= 1.0 else to_csr(u, i, r, n, data.n_items)
            log(f"Exp2 [{mode}] fraction {frac:.0%}: {len(u):,} train rows")

            def add(method, task, t_train, extra):
                row = {"train_fraction": frac, "train_rows": int(len(u)), "method": method, "task": task}
                row.update(extra)
                row["train_seconds"] = round(t_train, 1)
                row["peak_rss_mb"] = round(peak_rss_mb())
                rec.add(row)
                if frac >= 1.0:
                    frac1[method] = row
                log(f"  {method}: " + ", ".join(f"{k}={v:.4f}" for k, v in extra.items() if k in ("RMSE", "NDCG@10")) + f" train {row['train_seconds']}s")

            def reuse(method):
                c = frac1.get(method)
                if frac >= 1.0 and c is not None:
                    add(method, c["task"], c["train_seconds"], {k: v for k, v in c.items() if k not in ("train_fraction", "train_rows", "method", "task", "train_seconds", "peak_rss_mb")})
                    return True
                return False

            if not reuse("UserItemBias"):
                t0 = time.time()
                m = M.UserItemBias().fit(u, i, r, n, data.n_items)
                t = time.time() - t0
                add("UserItemBias", "rating", t, ev.rating_metrics(m.predict, data))
                del m
            if not reuse("Popular"):
                t0 = time.time()
                m = M.Popular().fit(i, data.n_items)
                t = time.time() - t0
                add("Popular", "topk", t, ev.topk_metrics(m.recommend(eval_users, train), gt, glen))
                del m
            if not args.skip_als and not reuse("ALS"):
                t0 = time.time()
                m = M.ImplicitALSFull(tuned["als_dim"], tuned["als_reg"], tuned["als_iters"], tuned["als_alpha"], args.threads).fit(train)
                t = time.time() - t0
                add("ALS", "topk", t, ev.topk_metrics(m.recommend(eval_users), gt, glen))
                del m
            if not args.skip_als and tuned_full is not None and not reuse("ALS_tuned"):
                t0 = time.time()
                m = _als_tuned(tuned_full, args.threads).fit(train)
                t = time.time() - t0
                add("ALS_tuned", "topk", t, ev.topk_metrics(m.recommend(eval_users), gt, glen))
                del m
            if not args.skip_svd and not reuse("SVD"):
                t0 = time.time()
                m = M.BiasedMF(tuned["svd_dim"], n_epochs=args.svd_epochs, log=lambda s: None).fit(u, i, r, n, data.n_items)
                t = time.time() - t0
                add("SVD", "rating", t, ev.rating_metrics(m.predict, data))
                del m
            if frac < 1.0:
                del train
            gc.collect()
        plot_exp2(pd.DataFrame(rec.rows), out, name)


def plot_exp2(df: pd.DataFrame, out: Path, name: str = 'exp2') -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for method in ("UserItemBias", "SVD"):
        sub = df[df["method"] == method].sort_values("train_fraction")
        if len(sub):
            axes[0].plot(sub["train_fraction"], sub["RMSE"], marker="o", label=method)
    axes[0].set(title="Rating prediction (full)", xlabel="Train fraction per user", ylabel="RMSE")
    for method in ("ALS", "ALS_tuned", "Popular"):
        sub = df[df["method"] == method].sort_values("train_fraction")
        if len(sub):
            axes[1].plot(sub["train_fraction"], sub["NDCG@10"], marker="o", label=method)
    axes[1].set(title="Top-K NDCG@10 (full)", xlabel="Train fraction per user")
    for method in df["method"].unique():
        sub = df[df["method"] == method].sort_values("train_fraction")
        axes[2].plot(sub["train_fraction"], sub["train_seconds"], marker="o", label=method)
    axes[2].set(title="Train time (s)", xlabel="Train fraction per user", yscale="log")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{name}_plots.png", dpi=120)
    plt.close(fig)
