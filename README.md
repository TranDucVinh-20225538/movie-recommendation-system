# Movie Recommender System

**Course:** Web Mining · **Group 19** (4 members)

We compare classic recommenders on [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) using **`ratings_small.csv`** (~100k ratings). Two tasks:

1. **Rating prediction** — RMSE, MAE on warm test pairs  
2. **Top-K recommendation** — unseen movies only; Precision@K, Recall@K, NDCG@K (K = 5, 10, 20)

This README has **shared setup** plus **four member sections**: Part 1 Baselines and experiment/report setup (Trần Đức Vinh), Part 2 Collaborative filtering (Nguyen Minh Quan), Part 3 Content-based filtering (Nguyễn Lê Hoàng), Part 4 Deep learning (Trịnh Nhật Hưng).

---

## Member contributions

| Member | Student ID | Contribution |
|--------|-----------:|--------------|
| Trần Đức Vinh | 20225538 | Baselines (GlobalMean, UserItemBias, Popular); experiment and report setup (data split, evaluation pipeline, report) |
| Nguyen Minh Quan | 20225520 | Collaborative filtering (user/item kNN, SVD) |
| Nguyễn Lê Hoàng | 20235499 | Content-based filtering (Content TF-IDF); ALS and EASE |
| Trịnh Nhật Hưng | 202400107 | Deep learning component (NCF / NeuMF for rating prediction & Top-K on `ratings_small`) |

---

## Shared: layout

| Path | Purpose |
|------|---------|
| `scripts/download_data.py` | Download only five CSVs; prune large unused files |
| `src/data/preprocess.py` | Clean, join, build movie text |
| `src/split.py` | **Per-user** temporal train/test |
| `src/metrics.py` | Metrics + two Top-K ground-truth variants |
| `src/models/` | All algorithms |
| `src/experiment/tune.py` | Light validation tuning (kNN *k*, SVD/ALS size, NCF negatives/epochs) |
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

# Part 1 — Baselines and experiment/report setup

**Member:** Trần Đức Vinh (20225538)

### Baselines

#### Idea

Global mean; **user + item bias** for ratings; **most popular** unseen movies for Top-K.

#### Code

`src/models/baselines.py` · Exp2: `UserItemBias`, `Popular`

#### Run this part only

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

#### Hyperparameters

Bias shrinkage `reg = 5.0` in `BiasedBaseline`.

#### Exp1 results (full train)

| Method | RMSE | MAE | NDCG@10 | P@10 |
|--------|-----:|----:|--------:|-----:|
| GlobalMean | 1.052 | 0.835 | — | — |
| UserItemBias | **0.905** | **0.690** | — | — |
| Popular | — | — | 0.045 | 0.037 |

#### Exp2 (UserItemBias RMSE / Popular NDCG@10)

| Train % | RMSE | Popular NDCG@10 |
|--------:|-----:|----------------:|
| 10% | 1.033 | 0.025 |
| 25% | 1.002 | 0.030 |
| 50% | 0.956 | 0.032 |
| 100% | **0.905** | **0.045** |

#### Strengths / limitations

Strong, fast rating baselines; Popular is a serious Top-K baseline. No deep personalization beyond biases / counts.

#### Experiment and report setup

Shared work owned by this part: dataset download and preprocessing, the **per-user temporal split**, the metrics and tuning code, the experiment runners and the report.

- Data split and evaluation: `src/split.py`, `src/metrics.py`, `src/experiment/run_exp1.py`, `run_exp2.py`, full-data pipeline `src/full/`
- Report: `report/Report_19_movie_recommendation.pdf` (source `report/main.tex`)
- Details are in the **Shared** sections above and in the full-dataset section below.

---

# Part 2 — Collaborative filtering

**Member:** Nguyen Minh Quan (20225520)

Neighbourhood methods (user-kNN, item-kNN) and SVD. ALS and EASE are owned by Nguyễn Lê Hoàng (20235499).

### Neighbourhood collaborative filtering (kNN)

#### Idea

**User-based** and **item-based kNN** with **cosine similarity** on the rating matrix; predict or rank from neighbors.

#### Code

`src/models/knn.py`, `src/matrices.py`

#### Run this part only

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

#### Hyperparameters

`KNN_NEIGHBORS = 50` (tuned on validation; was 40).

#### Exp1 results

| Method | RMSE | MAE | NDCG@10 | P@10 |
|--------|-----:|----:|--------:|-----:|
| UserKNN | 0.986 | 0.766 | — | — |
| ItemKNN | 0.914 | 0.703 | — | — |
| **UserKNN_topk** | — | — | **0.072** | **0.060** |
| ItemKNN_topk | — | — | 0.031 | 0.029 |

**User-kNN** is the **best Top-K method** in Exp1. Item-kNN improved after the aggregation fix but stays below Popular on NDCG (sparse item space).

#### Exp2

See `UserKNN_topk` in `results/exp2_results.csv` (NDCG@10 rises from **0.016** at 10% train to **0.072** at 100%).

#### Strengths / limitations

Interpretable; user-kNN excels here. Item similarity matrix is memory-heavy; item-kNN ranking weaker than user-kNN on this data.

---

### Matrix factorization (SVD, ALS)

#### Idea

- **SVD (biased MF, SGD):** minimize squared error on ratings.  
- **ALS (implicit):** confidence `1 + α × rating` on observed entries; Top-K from latent dot products (`implicit` library).

#### Code

`src/models/svd.py`, `src/models/als.py`

#### Run this part only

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

#### Hyperparameters (after tuning)

| Param | Value |
|-------|------:|
| `SVD_LATENT_DIM` | 64 |
| `SVD_EPOCHS` | 30 |
| `ALS_LATENT_DIM` | 64 |
| `ALS_ALPHA` | 40 |
| `ALS_ITERATIONS` | 20 |
| `ALS_REG` | 0.08 |

#### Exp1 results

| Method | RMSE | MAE | NDCG@10 | P@10 |
|--------|-----:|----:|--------:|-----:|
| SVD (rating) | 0.917 | 0.703 | — | — |
| ALS (Top-K) | — | — | **0.062** | **0.053** |
| Popular | — | — | 0.045 | 0.037 |
| SVD_topk | — | — | 0.015 | 0.012 |

**ALS beats Popular** on NDCG@10 and P@10 after the `implicit` fix. **SVD_topk** is still below Popular: SVD is trained for **RMSE**, not ranking.

#### Exp2 (100% train)

| | SVD RMSE | ALS NDCG@10 | Popular NDCG@10 |
|--|---------:|------------:|----------------:|
| 100% | 0.917 | **0.062** | 0.045 |

ALS and UserKNN improve with more data at all fractions in `exp2_results.csv`.

#### Strengths / limitations

SVD/ALS scale; ALS is fast with `implicit`. SVD ranking needs extra objectives or re-ranking to match kNN/ALS on Top-K.

---

### EASE and the full dataset

On the full dataset (`ratings.csv`, ~26M ratings) the collaborative-filtering methods are item-kNN, SVD, ALS (including tuned ALS) and EASE; user-kNN is skipped there because a dense user-user similarity matrix would need about 110 GB of RAM. See **Full dataset** below for the results: EASE is the best Top-K method (strong-generalization NDCG@10 0.2930), and SVD is the best rating predictor (RMSE 0.8044).

---

# Part 3 — Content-based filtering

**Member:** Nguyễn Lê Hoàng (20235499)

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
# Part 4 — Deep learning

**Member:** Trịnh Nhật Hưng (202400107)

### Idea

**Neural Collaborative Filtering (NeuMF, D2L / He et al. 2017)** fusing a **GMF** branch (element-wise product of user/item embeddings) and an **MLP** branch (concatenated embeddings through dense ReLU + Dropout layers) in PyTorch:

- **Rating prediction (`NCF`):** linear head predicting zero-centered ratings trained with `MSELoss` and AdamW.  
- **Top-K recommendation (`NCF_topk`):** `BCEWithLogitsLoss` with per-epoch vectorized negative sampling (`num_negatives` unobserved items per positive interaction).

### Code

`src/models/ncf.py` (`_NeuMF`, `NCFRecommender`) · `ratings_small` scope (`Exp1` + `Exp2`).  
*(Published deep models Mult-VAE and RecVAE in the full-dataset benchmark table remain reference numbers copied from their papers; we did not train them.)*

### Run this part only

```bash
PYTHONPATH=. python3 -c "
from src.experiment.common import load_or_preprocess, rating_metrics_on_test, topk_metrics_on_test
from src.models.ncf import NCFRecommender
from src import config
_, _, b = load_or_preprocess()
ncf_r = NCFRecommender(task='rating', n_epochs=config.NCF_RATING_EPOCHS, reg=config.NCF_RATING_REG, batch_size=1024).fit(b.train)
ncf_k = NCFRecommender(task='topk', n_epochs=config.NCF_EPOCHS, num_negatives=config.NCF_NEGATIVES).fit(b.train)
print('NCF', rating_metrics_on_test(ncf_r, b.test_warm))
print('NCF_topk', topk_metrics_on_test(ncf_k, b.train, b.test_warm))
"
```

### Hyperparameters (after tuning)

| Param | Value |
|-------|------:|
| `NCF_GMF_DIM` / `NCF_MLP_DIM` | 32 / 32 |
| `NCF_MLP_LAYERS` / `NCF_DROPOUT` | `(64, 32, 16)` / 0.2 |
| `NCF_LR` | 1e-3 |
| `NCF_RATING_EPOCHS` / `NCF_RATING_REG` | 6 / 1e-2 |
| `NCF_EPOCHS` / `NCF_NEGATIVES` / `NCF_REG` (Top-K, tuned) | 8 / 8 / 1e-3 |

### Exp1 results

| Method | RMSE | MAE | NDCG@10 | P@10 | R@10 | NDCG@10_rel4 |
|--------|-----:|----:|--------:|-----:|-----:|-------------:|
| **NCF (rating)** | **0.885** | **0.673** | — | — | — | — |
| **NCF_topk** | — | — | **0.072** | **0.060** | 0.075 | 0.076 |

**NCF** achieves the best rating accuracy (**0.885** RMSE, beating `UserItemBias` 0.905 and `SVD` 0.918), and **NCF_topk** achieves the highest `NDCG@10` (**0.072**, ahead of `UserKNN_topk` 0.071 and `ALS` 0.064).

### Exp2

| Train % | `NCF` RMSE | `NCF` MAE | `NCF_topk` NDCG@10 | `NCF_topk` P@10 |
|--------:|-----------:|----------:|-------------------:|----------------:|
| 10% | 1.045 | 0.828 | 0.026 | 0.022 |
| 25% | 1.017 | 0.784 | 0.027 | 0.023 |
| 50% | **0.956** | 0.733 | **0.040** | **0.035** |
| 100% | **0.885** | **0.673** | **0.072** | **0.060** |

### Strengths / limitations

Captures non-linear user–item interactions for both explicit rating prediction and implicit Top-K ranking; fast on GPU (~0.8s rating / ~5.4s Top-K on `ratings_small`). Needs careful regularization/early epoch stopping on small data and negative sampling tuning; not extended to the 26M full `ratings.csv` pipeline.

---

## Combined Exp1 table

`results/exp1_results.csv` · 671 Top-K users (chronological GT)

| method | RMSE | MAE | NDCG@10 | P@10 | R@10 |
|--------|-----:|----:|--------:|-----:|-----:|
| GlobalMean | 1.053 | 0.836 | | | |
| UserItemBias | 0.905 | 0.690 | | | |
| UserKNN | 0.987 | 0.767 | | | |
| ItemKNN | 0.914 | 0.704 | | | |
| SVD | 0.918 | 0.703 | | | |
| **NCF** | **0.885** | **0.673** | | | |
| Popular | | | 0.045 | 0.037 | 0.046 |
| ALS | | | 0.064 | 0.054 | 0.070 |
| ContentTFIDF | | | 0.023 | 0.019 | 0.021 |
| **NCF_topk** | | | **0.072** | **0.060** | 0.075 |
| UserKNN_topk | | | 0.071 | 0.059 | **0.075** |
| ItemKNN_topk | | | 0.030 | 0.028 | 0.034 |
| SVD_topk | | | 0.016 | 0.012 | 0.015 |

**Sanity:** **NCF_topk**, **UserKNN_topk**, and **ALS** beat **Popular** on NDCG@10. **ItemKNN_topk** and **SVD_topk** lag Popular (ranking vs RMSE / incomplete neighbor aggregation before fix).

High-rating variant: see `*_rel4` columns in CSV (659 users with ≥1 relevant test movie).

---

## Exp2 summary

- **Train fraction:** 10%, 25%, 50%, 100% of each user’s chronological **train** rows; **test fixed**.  
- All listed methods produce metrics at **every** fraction (`results/exp2_results.csv`).  
- Plots: `results/exp2_plots.png`, `results/exp2_training_time.png`.

**Trend:** RMSE improves toward **0.885** (NCF) / **0.905** (bias) / **0.918** (SVD) at 100% train; NCF_topk NDCG@10 grows from **0.026** (10%) to **0.072** (100%), ALS from ~0.011 to **0.064**, and UserKNN_topk from **0.016** to **0.071**.

---

## Full dataset (ratings.csv, ~26M ratings)

**Final report:** [`report/Report_19_movie_recommendation.pdf`](report/Report_19_movie_recommendation.pdf) (LaTeX source `report/main.tex`, tables generated from `results/` by `report/build_tables.py`).

The same project run on the **full** `ratings.csv` (26,024,289 ratings, 270,896 users, 45,115 movies). Code: `src/full/`, `src/experiment/run_benchmarks.py`; project results go to **`results/full/`**, the comparison with published work to **`results/bench/`**. The `ratings_small` code and results above are untouched. The structure is the same as before: **Exp1** (method comparison) and **Exp2** (effect of training-set size). Two evaluation settings are used:

| Part | Protocol |
|------|----------|
| Exp1 rating prediction (RMSE, MAE) | per-user temporal 80/20 split (as in the small-data experiments) |
| **Exp1 Top-K (P/R/NDCG@K)** | **strong generalization, as in the Mult-VAE / EASE papers**: held-out users, random 80% of their items as fold-in, 20% as target, so the numbers are comparable with published ones (details below) |
| Exp2 (train-size effect) | per-user temporal split, subsample of each user's train history |
| Comparison with published results | benchmarks A/B/C (below) |

### How to run (one command)

```bash
bash scripts/run_full.sh                    # (data download if needed) Exp1 + Exp2 on the temporal split, then Top-K strong generalization + benchmarks
THREADS=2 bash scripts/run_full.sh          # fewer CPU threads (default 4)
bash scripts/run_full.sh --only new         # only the new models (see below) + the Top-K/benchmark part; skips Exp2
bash scripts/run_full.sh --only bench       # only: Exp1 Top-K (strong generalization) + comparison with published results
bash scripts/run_full.sh --skip-bench       # only Exp1/Exp2 on the temporal split
bash scripts/run_full.sh --only bench --bench-args "--svdpp"   # + scikit-surprise SVD++ on ratings_small (slow; needs scikit-surprise)
# equivalent entry points:
python -m src.experiment.run_exp1 --dataset full     # (small is the default)    python -m src.experiment.run_exp2 --dataset full
python -m src.full.tune                               # re-tune ALS / EASE / item-kNN / SVD ranking -> results/tuned_params_full.json
python scripts/download_data.py --source huggingface --full   # ratings.csv (710 MB) + links.csv
```

Runs at `nice 10` (and under `caffeinate` on macOS), methods one at a time, 4 threads by default. Needs `implicit` and `numba` (wheels for macOS arm64; if `implicit` has to compile: `brew install libomp`). `scikit-surprise` is optional (only for the Surprise rows of benchmark A). Hyper-parameters are tuned on validation data only and stored in `results/tuned_params_full.json` (temporal Exp1/Exp2) and `results/tuned_params_bench.json` (strong generalization, RMSE benchmark), so a run does not re-tune (`--tune` / `python -m src.full.tune` re-tunes).

### Data and temporal split (Exp1 rating prediction, Exp2)

| Stage | Ratings | Users | Movies |
|-------|--------:|------:|-------:|
| Raw `ratings.csv` | 26,024,289 | 270,896 | 45,115 |
| After filter (>= 20 / user, >= 20 / movie) | 24,709,996 | 166,317 | 16,705 |
| Train (first 80% of each user) | 19,702,542 | 166,317 | 16,705 |
| Warm test (last 20% of each user) | 5,007,454 | 166,317 | - |

Compact numpy arrays (int32/float32), no per-rating Python objects; loading peaks at 1.7 GB. RMSE/MAE use all 5.0M test rows.

### Exp1 — rating prediction (temporal split; run on the Mac)

| Method | RMSE | MAE |
|--------|-----:|----:|
| GlobalMean | 1.055 | 0.830 |
| UserItemBias | 0.887 | 0.675 |
| SVD (biased MF, numba SGD, 64 factors, 20 epochs) | **0.804** | **0.607** |

(The pure-Python SGD of `src/models/svd.py` is far too slow for ~20M ratings, so the full mode uses a numba SGD biased-MF; `src/full/models.py`.) User-kNN is skipped on the full data (a 166k x 166k user-user similarity does not fit in RAM).

### Exp1 — Top-K recommendation, strong generalization (paper protocol)

Protocol of Liang et al. 2018 (Mult-VAE) and Steck 2019 (EASE) on the full `ratings.csv`: ratings >= 4 are positives, users with >= 5 positives, 10,000 validation + 10,000 test users are **held out** (never seen in training; item vocabulary = items with >= 20 positives among training users, capped at 17,000). For every held-out user a random 80% of the items is the fold-in history (models see only this), the other 20% is the target; fold-in items are never recommended. P@K = hits/K, R@K = hits/|target|, NDCG@K with ideal DCG over min(K,|target|) (the proposal metrics); the "(Liang)" columns are Recall@20/50 normalized by min(k,|target|) and NDCG@100 exactly as in the papers. Hyper-parameters are tuned on the validation users. Numbers below are from the final run on the Mac (`results/full/exp1_topk_strong_results.*`).

| method | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Recall@20 (Liang) | Recall@50 (Liang) | NDCG@100 | train_seconds | n_eval_users |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Popular | 0.0924 | 0.0576 | 0.1106 | 0.0756 | 0.0901 | 0.1105 | 0.0608 | 0.1435 | 0.1199 | 0.1572 | 0.2318 | 0.1671 | 0.0000 | 9986 |
| ItemKNN (cosine, all items) | 0.1685 | 0.1239 | 0.2122 | 0.1330 | 0.1837 | 0.2114 | 0.1001 | 0.2581 | 0.2217 | 0.2791 | 0.3775 | 0.2813 | 33.1000 | 9986 |
| EASE (lambda=1000.0) | 0.2386 | 0.1703 | 0.2957 | 0.1883 | 0.2510 | 0.2930 | 0.1427 | 0.3508 | 0.3064 | 0.3812 | 0.5027 | 0.3759 | 39.2000 | 9986 |
| ALS / iALS (implicit, f=128, alpha=20.0, reg=1.0) | 0.1787 | 0.1537 | 0.2255 | 0.1487 | 0.2318 | 0.2378 | 0.1173 | 0.3309 | 0.2611 | 0.3515 | 0.4870 | 0.3409 | 230.0000 | 9986 |
| Content TF-IDF (genres, overview, keywords, cast, director) | 0.0302 | 0.0239 | 0.0399 | 0.0234 | 0.0339 | 0.0394 | 0.0180 | 0.0469 | 0.0417 | 0.0501 | 0.0720 | 0.0573 | 1.5000 | 9986 |

Observations: every personalized method beats Popular by a large margin; **EASE is best**, tuned iALS second, item-kNN third; Content TF-IDF is weak (movie text only). SVD (biased MF) is a rating model and has no fold-in for unseen users, so it is not part of this table; its ranking quality is only measured in the temporal setting below.

### Exp1 — Top-K on the temporal split (secondary, harder realistic setting)

Same split as the rating experiment (users seen in training, predict their **next** movies; 10,000 sampled test users; ground truth = next 10 test movies). All rows were run on the Mac (`results/full/exp1_results.*`).

| Method | P@10 | R@10 | NDCG@10 |
|--------|-----:|-----:|--------:|
| Popular | 0.039 | 0.047 | 0.046 |
| ALS (params tuned on ratings_small) | 0.054 | 0.067 | 0.062 |
| ItemKNN (top 5,000 items) | 0.063 | 0.076 | 0.075 |
| SVD ranking (unfiltered) | 0.012 | 0.014 | 0.014 |
| Content TF-IDF | 0.011 | 0.013 | 0.014 |
| **New:** ALS_tuned (64 factors, alpha 0.3, reg 0.1, rating confidence) | 0.069 | 0.084 | 0.079 |
| **New:** EASE (lambda 1000) | 0.072 | 0.088 | **0.084** |
| **New:** ItemKNN over all 16,705 items | 0.063 | 0.076 | 0.075 |
| **New:** SVD ranking, filtered/blended with log-popularity | 0.040 | 0.049 | 0.049 |

SVD_topk_filtered ranks only items with >= N train ratings and blends in log-popularity (N and the blend weight tuned on a validation split; the tuning picked N=0 with a strong popularity blend, i.e. SVD only re-orders a popularity ranking).

### New methods and tuning (all tuned on validation data, never on test)

- **EASE** (Steck 2019): closed-form item-item autoencoder on the binarized train matrix; Gram matrix built sparsely, inverted in float32 in place; lambda tuned in {100 ... 10,000}. Biggest Top-K gain.
- **ALS (implicit)**: staged grid over factors, alpha, reg, confidence mode (rating / binary / BM25) and iterations on a validation world built from the train set (last 20% of each user's train items as target, 30,000-user sample). Best: low alpha. The tuned parameters are in `results/tuned_params_full.json`.
- **Item-kNN** over all items with the neighbour count tuned (all neighbours won); **SVD ranking** filter/blend as above.

### Exp2 — effect of training-set size (temporal split, run on the Mac, both modes)

Exp2 uses x% of every user's train history (10/25/50/100%), same test set. The original variant takes the **oldest** x% (`first`). This is **not a bug but a time gap**: with only the oldest 10% of a user's history, the test items are far in the future of the training data, so models that personalize on old taste fall behind Popular (e.g. ALS 0.013 vs Popular 0.026 NDCG@10 at 10%). Taking the **most recent** x% (`last`) removes the effect. `run_full.sh` therefore runs `first` (original) **and** `last`:

| Train fraction | UserItemBias RMSE | SVD RMSE | Popular NDCG@10 | ALS NDCG@10 (`first`, Mac) | ALS NDCG@10 (`last`, Mac) | ALS_tuned NDCG@10 (`last`, Mac) |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 0.974 | 0.951 | 0.026 | 0.013 | 0.080 | 0.070 |
| 25% | 0.943 | 0.912 | 0.029 | 0.018 | 0.073 | 0.078 |
| 50% | 0.918 | 0.866 | 0.035 | 0.026 | 0.061 | 0.070 |
| 100% | 0.887 | 0.804 | 0.046 | 0.062 | 0.062 | 0.079 |

(All numbers from the final Mac run: `results/full/exp2_results.*` and `exp2_last_results.*`.) With the most recent history, ALS beats Popular at every size and 10% of the *latest* ratings is already about as good as all of them, while for rating prediction (RMSE) more data keeps helping. Plots: `results/full/exp2_*_plots.png`. Strong-generalization scaling (fraction of training **users**) and SVD scaling (fraction of training **ratings**) are in `results/bench/bench_c2_scaling.md` and `bench_b2_scaling_rmse.md`.

### Comparison with published results (extra; `results/bench/`)

Datasets differ from the papers (ours: ~26M-rating MovieLens-derived file; theirs ML-20M / ML-10M / `ratings_small`), so these are context, not a leaderboard; published numbers are copied from the papers / notebooks (links under each table). Values below: final Mac run.

**A. `ratings_small`, random 5-fold CV, RMSE** (source: [Kaggle notebook by rounakbanik](https://www.kaggle.com/code/rounakbanik/movie-recommender-systems), Surprise SVD 0.8963; second notebook 0.8976)

| method | RMSE (mean) | RMSE (std) | MAE (mean) | MAE (std) |
| --- | --- | --- | --- | --- |
| GlobalMean | 1.0581 | 0.0066 | 0.8498 | 0.0054 |
| UserItemBias | 0.8985 | 0.0050 | 0.6886 | 0.0033 |
| SVD (ours, numba; Surprise-default settings) | 0.8976 | 0.0035 | 0.6908 | 0.0024 |
| PUBLISHED: Surprise SVD, rounakbanik Kaggle notebook (ratings_small, 5-fold) | 0.8963 |  |  |  |
| PUBLISHED: Surprise SVD, ibtesama Kaggle notebook (ratings_small, 5-fold) | 0.8976 |  |  |  |

Our numba SVD with Surprise-default settings gives RMSE 0.8976, equal to the published Surprise SVD results (0.8963 and 0.8976; the Surprise library itself was not installed on the Mac), which validates the MF implementation used everywhere else.

**B. Full ratings, random 90:10 split, RMSE** (source: Rendle et al. 2019, [arXiv:1905.01395](https://arxiv.org/abs/1905.01395), MovieLens-10M)

| method | RMSE | MAE | train s | dataset |
| --- | --- | --- | --- | --- |
| GlobalMean | 1.0651 | 0.8467 |  | ours (~26M ML) |
| UserItemBias | 0.8860 | 0.6773 | 1.0000 | ours (~26M ML) |
| SVD / biased MF (numba SGD), 64 factors, reg 0.01 | 0.7877 | 0.5962 | 110.6000 | ours (~26M ML) |
| SVD / biased MF (numba SGD), 128 factors, reg 0.02 | 0.7888 | 0.5985 | 181.8000 | ours (~26M ML) |
| PUBLISHED: SGD MF (Rendle et al. 2019, ML-10M, 90:10) | 0.7720 |  |  | ML-10M |
| PUBLISHED: Bayesian MF (Rendle et al. 2019, ML-10M, 90:10) | 0.7633 |  |  | ML-10M |
| PUBLISHED: best result reported there (ML-10M, 90:10) | 0.7485 |  |  | ML-10M |

Our untuned-ish SGD MF (20 epochs, short regularization grid) is within ~0.015 RMSE of the *heavily tuned* SGD-MF baseline of Rendle et al. on a different, larger and sparser dataset; their best (0.7485) uses far more elaborate models and tuning.

**C. Strong-generalization Top-K, Recall@20 / Recall@50 / NDCG@100** (sources: EASE [arXiv:1905.03375](https://arxiv.org/abs/1905.03375), Mult-VAE [arXiv:1802.05814](https://arxiv.org/abs/1802.05814), iALS revisited [arXiv:2110.14037](https://arxiv.org/abs/2110.14037), RecVAE [arXiv:1912.11160](https://arxiv.org/abs/1912.11160); ML-20M)

| method | Recall@20 | Recall@50 | NDCG@100 |
| --- | --- | --- | --- |
| Popular | 0.1572 | 0.2318 | 0.1671 |
| ItemKNN (cosine, all items) | 0.2791 | 0.3775 | 0.2813 |
| EASE (lambda=1000.0) | 0.3812 | 0.5027 | 0.3759 |
| ALS / iALS (implicit, f=128, alpha=20.0, reg=1.0) | 0.3515 | 0.4870 | 0.3409 |
| Content TF-IDF (genres, overview, keywords, cast, director) | 0.0501 | 0.0720 | 0.0573 |
| PUBLISHED Popularity (EASE/Mult-VAE protocol, ML-20M) | 0.1620 |  | 0.1910 |
| PUBLISHED EASE (Steck 2019, ML-20M) | 0.3910 | 0.5210 | 0.4200 |
| PUBLISHED Mult-VAE^PR (Liang 2018, ML-20M) | 0.3950 | 0.5370 | 0.4260 |
| PUBLISHED tuned iALS (Rendle et al. 2021, ML-20M) | 0.3950 |  | 0.4250 |
| PUBLISHED RecVAE (Shenbin 2020, ML-20M) | 0.4140 | 0.5530 | 0.4420 |

The *ordering* of the methods matches the literature (EASE > tuned iALS > item-kNN >> Popular) and our EASE reaches 0.381 / 0.503 / 0.376 vs 0.391 / 0.521 / 0.420 published on ML-20M; Popular is close to the published value (0.157 vs 0.162 Recall@20). Our NDCG@100 is lower than on ML-20M because our file has a larger, sparser item catalogue and more light users. Mult-VAE and RecVAE are listed as published references only (not trained here).

### Runtime / memory

Final run on the Mac (Apple silicon, 10 cores, 16 GB RAM, 4 threads, nice 10): Exp1 + Exp2 (both modes) took 1,861 s (peak RSS 2,377 MB); the comparison benchmarks took 1,323 s (peak RSS 2,573 MB). Disk: ~0.95 GB in `data/raw/`.

---

## Skipped / future work

- Neural Collaborative Filtering (NCF): implemented on `ratings_small` (Part 4); not extended to full `ratings.csv` (~26M)  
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