# Movie Recommender System

**Course:** Web Mining · **Group 19** (4 members)

We compare classic recommenders on [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) using **`ratings_small.csv`** (~100k ratings). Two tasks:

1. **Rating prediction** — RMSE, MAE on warm test pairs  
2. **Top-K recommendation** — unseen movies only; Precision@K, Recall@K, NDCG@K (K = 5, 10, 20)

This README has **shared setup** plus **four member-owned sections** (Baselines, Neighborhood CF, Matrix Factorization, Content-Based).

---

## Shared: layout

| Path | Purpose |
|------|---------|
| `scripts/download_data.py` | Download only five CSVs; prune large unused files |
| `src/data/preprocess.py` | Clean, join, build movie text |
| `src/split.py` | **Per-user** temporal train/test |
| `src/metrics.py` | Metrics + two Top-K ground-truth variants |
| `src/models/` | All algorithms |
| `src/experiment/tune.py` | Light validation tuning (kNN *k*, SVD/ALS size) |
| `src/experiment/run_exp1.py` / `run_exp2.py` | Experiments |
| `results/` | Tables, plots, `split_stats.json`, `tuned_params.json` |

---

## Shared: dataset and download

**Required files only** (~**230 MB** in `data/raw/`; `credits.csv` is largest):

`ratings_small.csv`, `links_small.csv`, `movies_metadata.csv`, `credits.csv`, `keywords.csv`

| Resource | Approx. |
|----------|--------:|
| Disk (`data/raw/`) | ~230 MB |
| Optional full `ratings.csv` | ~700 MB (not downloaded by default) |
| RAM (Exp1 on `ratings_small`) | ~2–4 GB |

```bash
pip install -r requirements.txt
python scripts/download_data.py --source huggingface   # or --source kaggle
```

Mirror used in our runs: [jamil1016/Movie_Dataset](https://huggingface.co/datasets/jamil1016/Movie_Dataset).  
The download script **does not** fetch `ratings.csv` and **removes** unused files in `data/raw/` after download.

---

## Shared: preprocessing

`python -m src.data.preprocess`

1. Join ratings with `links_small` (`movieId` → `tmdbId`).  
2. Drop invalid IDs; filter users/movies with **&lt; 5** ratings (iterative).  
3. Parse JSON columns: genres, cast, crew (director), keywords.  
4. Output: `data/processed/ratings_clean.csv`, `movies_content.csv`.

Filtered pool: **90,015** ratings, **671** users, **3,493** movies.

---

## Shared: data split (per-user temporal)

### Why we changed from a global cut

An earlier **global** 80/20 time split put almost all test activity in a short calendar window. Most users in `ratings_small` rate in **bursts**, so only **~20 users** had warm test rows—Top-K metrics were unusable.

We now split **per user**:

- Sort each user’s ratings by `timestamp`.
- **First 80% → train**, **last 20% → test** (still “predict the past from the future” per user).
- Users with **&lt; 10** ratings (`MIN_USER_RATINGS_FOR_SPLIT`) stay **entirely in train** (no test rows). After filtering, **all 671 users** had ≥10 ratings and contributed test data.
- **Warm test:** drop test rows whose **movie never appears in the train catalog** (item cold-start for CF). Only **10** rows dropped (~0.05%).
- **Validation:** per-user 80/20 **inside train** for tuning (`src/experiment/tune.py`).

### Split stats (committed run)

| Metric | Value |
|--------|------:|
| Train rows / users / items | 71,758 / 671 / 3,491 |
| Test rows (warm) | 18,247 |
| Top-K eval users | **671** |
| Avg ground-truth size (chronological, max M=10) | **8.67** movies |

Full JSON: `results/split_stats.json`

### Top-K ground truth

- **Chronological (`M=10`):** each user’s first up-to-10 test movies by time (primary metrics).  
- **High-rating (`_rel4`):** test movies with **rating ≥ 4**, chronological, capped at M (reported with `_rel4` suffix in CSVs).  
- Recommendations exclude movies seen in that user’s **train** history.

---

## Shared: metrics and tuning

- **Rating:** RMSE, MAE on all warm test (user, movie, rating) rows.  
- **Top-K:** macro-average over users with non-empty ground truth (`n_users_eval` in results).  
- **Tuning:** small grids on validation NDCG@10 → `results/tuned_params.json` (e.g. kNN *k*=50, SVD dim=64, ALS dim=64, α=40).

**Optional:** `export OPENBLAS_NUM_THREADS=1` when running ALS (faster/more stable with `implicit`).

---

## Shared: run everything

```bash
pip install -r requirements.txt
python scripts/download_data.py --source huggingface
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1   # recommended

python -m src.data.preprocess
python -m src.experiment.run_exp1
python -m src.experiment.run_exp2
python -m src.demo --user-id 297
```

Seed: `RANDOM_SEED = 42` in `src/config.py`.

### Bugs fixed in this evaluation pass

| Issue | Fix |
|-------|-----|
| Global temporal split → ~20 warm users | **Per-user** temporal 80/20 |
| **ItemKNN** Top-K used only top-*k* neighbors per seed item | **Full** score vector `rated @ item_sim` (`src/models/knn.py`) |
| **Custom ALS** wrong on implicit confidence / updates | Replaced with battle-tested **`implicit`** ALS (`src/models/als.py`) |
| **Exp2** global train subsample dropped users | **Per-user** train subsample (`subsample_train_per_user`) |
| Content profile used only 10 liked titles | **Rating-weighted** TF-IDF profile over all liked movies (≥4 stars) |

---

# Part 1 — Baselines

**Owner:** *Member 1*

### Idea

Global mean; **user + item bias** for ratings; **most popular** unseen movies for Top-K.

### Code

`src/models/baselines.py` · Exp2: `UserItemBias`, `Popular`

### Run this part only

```bash
PYTHONPATH=. python3 -c "
from src.experiment.common import load_or_preprocess, rating_metrics_on_test, topk_metrics_on_test
from src.models.baselines import GlobalMeanBaseline, BiasedBaseline, MostPopularRecommender
_, _, b = load_or_preprocess()
print(rating_metrics_on_test(GlobalMeanBaseline().fit(b.train), b.test_warm))
print(rating_metrics_on_test(BiasedBaseline().fit(b.train), b.test_warm))
print(topk_metrics_on_test(MostPopularRecommender().fit(b.train), b.train, b.test_warm))
"
```

### Hyperparameters

Bias shrinkage `reg = 5.0` in `BiasedBaseline`.

### Exp1 results (full train)

| Method | RMSE | MAE | NDCG@10 | P@10 |
|--------|-----:|----:|--------:|-----:|
| GlobalMean | 1.052 | 0.835 | — | — |
| UserItemBias | **0.905** | **0.690** | — | — |
| Popular | — | — | 0.045 | 0.037 |

### Exp2 (UserItemBias RMSE / Popular NDCG@10)

| Train % | RMSE | Popular NDCG@10 |
|--------:|-----:|----------------:|
| 10% | 1.033 | 0.025 |
| 25% | 1.002 | 0.030 |
| 50% | 0.956 | 0.032 |
| 100% | **0.905** | **0.045** |

### Strengths / limitations

Strong, fast rating baselines; Popular is a serious Top-K baseline. No deep personalization beyond biases / counts.

---

# Part 2 — Neighborhood collaborative filtering

**Owner:** *Member 2*

### Idea

**User-based** and **item-based kNN** with **cosine similarity** on the rating matrix; predict or rank from neighbors.

### Code

`src/models/knn.py`, `src/matrices.py`

### Run this part only

```bash
PYTHONPATH=. python3 -c "
from src.experiment.common import load_or_preprocess, rating_metrics_on_test, topk_metrics_on_test
from src.models.knn import UserKNN, ItemKNN
from src import config
_, _, b = load_or_preprocess()
uk=UserKNN(config.KNN_NEIGHBORS).fit(b.train); ik=ItemKNN(config.KNN_NEIGHBORS).fit(b.train)
print('UserKNN', rating_metrics_on_test(uk, b.test_warm))
print('ItemKNN', rating_metrics_on_test(ik, b.test_warm))
print('UserKNN_topk', topk_metrics_on_test(uk, b.train, b.test_warm))
print('ItemKNN_topk', topk_metrics_on_test(ik, b.train, b.test_warm))
"
```

### Hyperparameters

`KNN_NEIGHBORS = 50` (tuned on validation; was 40).

### Exp1 results

| Method | RMSE | MAE | NDCG@10 | P@10 |
|--------|-----:|----:|--------:|-----:|
| UserKNN | 0.986 | 0.766 | — | — |
| ItemKNN | 0.914 | 0.703 | — | — |
| **UserKNN_topk** | — | — | **0.072** | **0.060** |
| ItemKNN_topk | — | — | 0.031 | 0.029 |

**User-kNN** is the **best Top-K method** in Exp1. Item-kNN improved after the aggregation fix but stays below Popular on NDCG (sparse item space).

### Exp2

See `UserKNN_topk` in `results/exp2_results.csv` (NDCG@10 rises from **0.016** at 10% train to **0.072** at 100%).

### Strengths / limitations

Interpretable; user-kNN excels here. Item similarity matrix is memory-heavy; item-kNN ranking weaker than user-kNN on this data.

---

# Part 3 — Matrix factorization

**Owner:** *Member 3*

### Idea

- **SVD (biased MF, SGD):** minimize squared error on ratings.  
- **ALS (implicit):** confidence `1 + α × rating` on observed entries; Top-K from latent dot products (`implicit` library).

### Code

`src/models/svd.py`, `src/models/als.py`

### Run this part only

```bash
PYTHONPATH=. python3 -c "
from src.experiment.common import load_or_preprocess, rating_metrics_on_test, topk_metrics_on_test
from src.models.svd import MatrixFactorizationSVD
from src.models.als import ImplicitALS
from src import config
_, _, b = load_or_preprocess()
svd=MatrixFactorizationSVD(n_factors=config.SVD_LATENT_DIM).fit(b.train)
als=ImplicitALS(n_factors=config.ALS_LATENT_DIM, alpha=config.ALS_ALPHA,
                iterations=config.ALS_ITERATIONS).fit(b.train)
print('SVD', rating_metrics_on_test(svd, b.test_warm))
print('SVD_topk', topk_metrics_on_test(svd, b.train, b.test_warm))
print('ALS_topk', topk_metrics_on_test(als, b.train, b.test_warm))
"
```

### Hyperparameters (after tuning)

| Param | Value |
|-------|------:|
| `SVD_LATENT_DIM` | 64 |
| `SVD_EPOCHS` | 30 |
| `ALS_LATENT_DIM` | 64 |
| `ALS_ALPHA` | 40 |
| `ALS_ITERATIONS` | 20 |
| `ALS_REG` | 0.08 |

### Exp1 results

| Method | RMSE | MAE | NDCG@10 | P@10 |
|--------|-----:|----:|--------:|-----:|
| SVD (rating) | 0.917 | 0.703 | — | — |
| ALS (Top-K) | — | — | **0.062** | **0.053** |
| Popular | — | — | 0.045 | 0.037 |
| SVD_topk | — | — | 0.015 | 0.012 |

**ALS beats Popular** on NDCG@10 and P@10 after the `implicit` fix. **SVD_topk** is still below Popular: SVD is trained for **RMSE**, not ranking.

### Exp2 (100% train)

| | SVD RMSE | ALS NDCG@10 | Popular NDCG@10 |
|--|---------:|------------:|----------------:|
| 100% | 0.917 | **0.062** | 0.045 |

ALS and UserKNN improve with more data at all fractions in `exp2_results.csv`.

### Strengths / limitations

SVD/ALS scale; ALS is fast with `implicit`. SVD ranking needs extra objectives or re-ranking to match kNN/ALS on Top-K.

---

# Part 4 — Content-based filtering

**Owner:** *Member 4*

### Idea

TF-IDF on **genres + overview + keywords + top cast + director**. User profile = **rating-weighted** average of vectors for movies rated **≥ 4**. Recommend unseen movies with highest cosine similarity.

### Code

`src/data/preprocess.py` (text), `src/models/content.py`

### Run this part only

```bash
PYTHONPATH=. python3 -m src.demo --user-id 297
# or metrics-only:
PYTHONPATH=. python3 -c "
from src.experiment.common import load_or_preprocess, topk_metrics_on_test
from src.models.content import ContentBasedRecommender
_, movies, b = load_or_preprocess()
print(topk_metrics_on_test(ContentBasedRecommender().fit(movies, b.train), b.train, b.test_warm))
"
```

### Hyperparameters

`HIGH_RATING_THRESHOLD = 4.0`, `max_features = 20000`, English stop words.

### Exp1 results

| NDCG@10 | P@10 | NDCG@10_rel4 |
|--------:|-----:|-------------:|
| 0.023 | 0.019 | 0.025 |

Below CF methods but **non-zero** and stable; can recommend from metadata alone (useful for new items with text).

### Exp2

Content TF-IDF at 100% train: NDCG@10 **0.023** (`exp2_results.csv`).

### Strengths / limitations

Cold-start items with metadata; no crowd needed at serve time. Weaker than CF on accuracy here; bag-of-words misses nuance.

---

## Combined Exp1 table

`results/exp1_results.csv` · 671 Top-K users (chronological GT)

| method | RMSE | MAE | NDCG@10 | P@10 | R@10 |
|--------|-----:|----:|--------:|-----:|-----:|
| GlobalMean | 1.052 | 0.835 | | | |
| UserItemBias | **0.905** | **0.690** | | | |
| UserKNN | 0.986 | 0.766 | | | |
| ItemKNN | 0.914 | 0.703 | | | |
| SVD | 0.917 | 0.703 | | | |
| Popular | | | 0.045 | 0.037 | 0.046 |
| ALS | | | 0.062 | 0.053 | 0.069 |
| ContentTFIDF | | | 0.023 | 0.019 | 0.021 |
| **UserKNN_topk** | | | **0.072** | **0.060** | **0.076** |
| ItemKNN_topk | | | 0.031 | 0.029 | 0.036 |
| SVD_topk | | | 0.015 | 0.012 | 0.015 |

**Sanity:** **UserKNN_topk** and **ALS** beat **Popular** on NDCG@10. **ItemKNN_topk** and **SVD_topk** lag Popular (ranking vs RMSE / incomplete neighbor aggregation before fix).

High-rating variant: see `*_rel4` columns in CSV (658 users with ≥1 relevant test movie).

---

## Exp2 summary

- **Train fraction:** 10%, 25%, 50%, 100% of each user’s chronological **train** rows; **test fixed**.  
- All listed methods produce metrics at **every** fraction (`results/exp2_results.csv`).  
- Plots: `results/exp2_plots.png`, `results/exp2_training_time.png`.

**Trend:** RMSE improves toward **0.905** (bias) / **0.917** (SVD) at 100% train; ALS NDCG@10 grows from ~0.009 (10%) to **0.062** (100%); UserKNN_topk from **0.016** to **0.072**.

---

## Full dataset (ratings.csv, ~26M ratings)

A second mode runs the same comparison on the **full** `ratings.csv` (26,024,289 ratings, 270,896 users, 45,115 movies). It lives in `src/full/` and writes to **`results/full/`**; the `ratings_small` code and results above are untouched. (`results/full_sample/` is only a smoke test on a 10% user sample.)

### How to run (one command)

```bash
bash scripts/run_full.sh                    # venv + deps + download if missing + Exp1 + Exp2 -> results/full/
THREADS=2 bash scripts/run_full.sh          # fewer CPU threads (default 4)
bash scripts/run_full.sh --exp 1            # only Exp1   (all flags: python -m src.full.run_full --help)
bash scripts/run_full.sh --user-frac 0.1 --out results/full_sample    # quick smoke test
# equivalent entry points:
python -m src.experiment.run_exp1 --dataset full      # (small is the default)
python -m src.experiment.run_exp2 --dataset full
python scripts/download_data.py --source huggingface --full   # ratings.csv (710 MB) + links.csv
```

The script skips the download when the CSVs already exist in `data/raw/`, runs with `nice -n 10` (and `caffeinate` on macOS), and runs methods one at a time. Works on macOS (Apple Silicon) and Linux; needs `implicit` and `numba` (both ship wheels; if `implicit` must compile on macOS: `brew install libomp`).

### Preprocessing / split (differences from small mode)

- `ratings.csv` is streamed in chunks into flat `int32/float32` numpy arrays (no per-rating Python objects); loading peaks at ~1.7 GB.
- Iterative filter: users with **< 20** ratings and movies with **< 20** ratings are removed until stable (small mode uses 5/5).
- Same per-user temporal 80/20 split; test restricted to train items ("warm"). Content TF-IDF uses the full `links.csv` for movieId -> tmdbId.
- Top-K: **10,000 randomly sampled test users** (seed 42); ground truth = first up-to-10 test movies in time order; K = 5, 10, 20. RMSE/MAE use **all** warm test rows.
- Hyper-parameters are reused from `results/tuned_params.json` (SVD dim 64, ALS dim 64, alpha 12, 20 iterations, reg 0.08). No retuning.

Counts (measured with the loader on the real file):

| Stage | Ratings | Users | Movies |
|-------|--------:|------:|-------:|
| Raw `ratings.csv` | 26,024,289 | 270,896 | 45,115 |
| After filter (>= 20 / user, >= 20 / movie) | 24,709,996 | 166,317 | 16,705 |
| Train (80% per user) | 19,702,542 | 166,317 | 16,705 |
| Warm test (20% per user) | 5,007,454 | 166,317 | - |

### Methods on the full data

| Method | Status | Notes |
|--------|--------|-------|
| GlobalMean, UserItemBias | run | same shrunk-bias formula, vectorized |
| Popular | run | Top-K |
| ALS | run | `implicit`, confidence 1 + alpha * rating, float32, `num_threads` = `--threads` |
| SVD (biased MF) | run | The pure-Python SGD of `src/models/svd.py` is far too slow for ~20M ratings, so full mode uses a **numba SGD biased-MF** (`src/full/models.py`, serial = deterministic, 20 epochs, lr 0.007 x 0.93/epoch, reg 0.02). RMSE/MAE + Top-K (`SVD_topk`) |
| Item-kNN | run, **restricted** | exact cosine on the **5,000 most popular** train movies (chunked dense products), recommends only among them (`--knn-items`) |
| Content TF-IDF | run | rating-weighted profiles, built only for the evaluated users |
| User-kNN | **skipped** | needs a ~166k x 166k user-user similarity (~110 GB dense) |
| Exp2 | run | 10/25/50/100% of each user's train history for UserItemBias, Popular, ALS, SVD; train times recorded (100% row reuses Exp1) |

Item-kNN rating prediction and the `_rel4` Top-K variant are not computed in full mode.

### Runtime / memory

The numbers below come from **sample runs on a 4-thread Linux box**, not from the full run (the full run is meant for your machine). Peak RSS grew linearly with data: 0.9 GB (1.8M train rows, 10% of users), 1.3 GB (5.8M), 1.8 GB (~11.6M); extrapolated peak for the full data (19.7M train rows) is **~2.5-3 GB**, far under 6-7 GB. Largest single steps: content table (~0.6 GB), ALS/SVD fit, item-kNN (one 20k-user dense chunk, ~0.4 GB).

Expected full-data time at 4 threads: ALS ~35-60 s, SVD ~1.5-2.5 min, item-kNN ~0.5-1 min, content ~1 min; whole run (Exp1 + Exp2) roughly **10-20 minutes** plus the content-table build (~20-60 s, cached in `data/processed/full/`). Disk: ~0.95 GB in `data/raw/`.

### Smoke-test results (10% random user sample — NOT the full results)

16,429 users, 7,544 movies, 1.84M train / 0.47M test rows (`results/full_sample/`).

| method | RMSE | MAE | P@10 | R@10 | NDCG@10 |
|--------|-----:|----:|-----:|-----:|--------:|
| GlobalMean | 1.054 | 0.830 | | | |
| UserItemBias | 0.893 | 0.680 | | | |
| SVD | 0.840 | 0.637 | | | |
| Popular | | | 0.038 | 0.047 | 0.047 |
| ALS | | | 0.052 | 0.065 | 0.059 |
| ItemKNN (top-5000) | | | 0.061 | 0.076 | 0.075 |
| ContentTFIDF | | | 0.014 | 0.017 | 0.019 |
| SVD_topk | | | 0.010 | 0.012 | 0.012 |

The real tables will be in `results/full/exp1_results.md` and `results/full/exp2_results.md` after you run the script.

---

## Skipped / future work

- Neural Collaborative Filtering (NCF)  
- Hybrid CF + content  
- Full ratings.csv (~26M): done, see the Full dataset section above
- Reinforcement-learning recommenders (survey only)

---

## References

1. Vũ Hữu Tiệp — Neighborhood-Based Collaborative Filtering (ML cơ bản).  
2. Viblo — Content-based Filtering.  
3. Afsar et al. — RL-based Recommender Systems (arXiv:2101.06286).  
4. Zhang et al. — D2L Recommender Systems (https://www.d2l.ai/chapter_recommender-systems/).  
5. Banik — The Movies Dataset (Kaggle).  
6. Koren, Bell, Volinsky — Matrix Factorization Techniques (IEEE Computer, 2009).

---

*Replace Member 1–4 placeholders with your names in the written report.*