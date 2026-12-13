# Movie Recommender System

**Course:** Web Mining · **Group 19** (4 members)

A group project that compares classic recommender approaches on [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) (MovieLens ratings + TMDB metadata). We address two tasks:

1. **Rating prediction** — predict a user’s star rating for a movie (RMSE, MAE).
2. **Top-K recommendation** — suggest K unseen movies a user may like (Precision@K, Recall@K, NDCG@K for K ∈ {5, 10, 20}).

This README is split into **four member-owned sections** (one per method family) plus shared setup and combined results.

---

## Shared: repository layout

| Path | Role |
|------|------|
| `scripts/download_data.py` | Download only the CSV files we use; prune large unused files |
| `src/data/preprocess.py` | Cleaning, joins, content text for TF-IDF |
| `src/split.py` | Temporal train/test and warm-start test filter |
| `src/metrics.py` | RMSE, MAE, Precision/Recall/NDCG@K |
| `src/models/` | Baselines, kNN, SVD, ALS, content-based |
| `src/experiment/run_exp1.py` | Compare all methods on one split |
| `src/experiment/run_exp2.py` | Train on 10/25/50/100% of train; plots |
| `src/demo.py` | Small CLI demo (ALS + content Top-10) |
| `results/` | Committed CSVs, Markdown summaries, plots |

---

## Shared: dataset and download

**Primary file for experiments:** `ratings_small.csv` (~100k ratings). Optional full `ratings.csv` (~26M rows) is **not** required.

**Files this project uses** (and only these are fetched by default):

- `ratings_small.csv`
- `links_small.csv`
- `movies_metadata.csv`
- `credits.csv`
- `keywords.csv`

### Disk and RAM (approximate)

| Resource | Estimate |
|----------|----------|
| `data/raw/` (five files above) | **~230 MB** on disk (`credits.csv` ~180–190 MB) |
| Full `ratings.csv` (optional, not downloaded) | **~700 MB** extra |
| Running Exp1 on `ratings_small` | **~2–4 GB RAM** (peak: item–item cosine similarity matrix) |

### How to download

```bash
pip install -r requirements.txt
# Hugging Face mirror (no Kaggle account; recommended if disk is tight)
python scripts/download_data.py --source huggingface

# Or Kaggle API (~/.kaggle/kaggle.json), per-file download (no full 944 MB zip)
python scripts/download_data.py --source kaggle
```

Mirror used in our runs: [jamil1016/Movie_Dataset](https://huggingface.co/datasets/jamil1016/Movie_Dataset).  
The script **deletes** unused files (e.g. `ratings.csv`, `links.csv`) from `data/raw/` after download unless you pass `--no-prune`.

Raw data is **not** committed (`data/raw/` is in `.gitignore`).

---

## Shared: preprocessing

Implemented in `src/data/preprocess.py` (`python -m src.data.preprocess`).

1. Join ratings with `links_small` (`movieId` → `tmdbId`); drop missing/invalid TMDB IDs.
2. Iteratively filter users and movies with **fewer than 5** ratings until stable (`MIN_USER_RATINGS`, `MIN_ITEM_RATINGS` in `src/config.py`).
3. Parse JSON-like columns: **genres**, **cast**, **crew** (director), **keywords**.
4. Build a per-movie text field for content-based filtering → `data/processed/movies_content.csv`.
5. Write cleaned ratings → `data/processed/ratings_clean.csv`.

After filtering on `ratings_small`: **90,015** ratings, **671** users, **3,493** movies (see script output when you run preprocess).

---

## Shared: data split and cold-start filtering

Implemented in `src/split.py`.

- Sort all ratings by **timestamp**.
- **Train:** first **80%**; **test:** last **20%** (no random shuffle).
- **Warm-start test:** keep only (user, movie) pairs where both appeared in train (required for collaborative scoring).
- **Top-K ground truth:** for each test user, the next **M = 10** movies by time in the warm test set; recommendations exclude movies already seen in train.

**Honest limitation:** on this global temporal split, almost all test rows are cold-start and are dropped. From `results/split_stats.json`:

| Statistic | Value |
|-----------|------:|
| Test rows (raw) | 18,003 |
| Test rows (warm) | 1,528 |
| Rows dropped | 16,475 (**91.5%**) |
| Test users (warm) | **20** |
| Train rows / users / items | 72,012 / 533 / 3,292 |

With only **20 warm test users**, **Top-K metrics are noisy** and should not be over-interpreted. Rating metrics use all **1,528** warm test pairs.

Per-user temporal 80/20 validation inside train is supported in `split.py` for tuning; the committed results use default hyperparameters in `src/config.py`.

---

## Shared: evaluation metrics

| Task | Metrics | Notes |
|------|---------|--------|
| Rating | **RMSE**, **MAE** | Lower is better; computed on warm test pairs |
| Top-K | **Precision@K**, **Recall@K**, **NDCG@K** | K = 5, 10, 20; average over users with ground truth; only unseen items recommended |

---

## Shared: setup and full pipeline

From the repo root:

```bash
pip install -r requirements.txt
python scripts/download_data.py --source huggingface   # or kaggle
export PYTHONPATH=.   # Windows: set PYTHONPATH=.

python -m src.data.preprocess
python -m src.experiment.run_exp1
python -m src.experiment.run_exp2
python -m src.demo --user-id 297
```

Random seed: `RANDOM_SEED = 42` in `src/config.py`.

---

# Part 1 — Baselines

**Owner:** *Member 1* (assign a real name in your report)

### Idea

Simple references before fancier models:

- **Global mean** — predict the average rating for everyone.
- **User/item bias** — global mean plus per-user and per-movie offsets (shrinkage toward the mean).
- **Most popular (Top-K)** — recommend the most-rated movies in train that the user has not seen.

### Code

- `src/models/baselines.py` — `GlobalMeanBaseline`, `BiasedBaseline`, `MostPopularRecommender`
- Wired in `src/experiment/common.py` → `run_exp1.py`
- Exp2 includes `UserItemBias` (rating) and `Popular` (Top-K) in `src/experiment/run_exp2.py`

### Run / inspect this part only

After preprocess, from Python (same split as the experiments):

```bash
PYTHONPATH=. python3 -c "
from src.experiment.common import load_or_preprocess, rating_metrics_on_test, topk_metrics_on_test
from src.models.baselines import GlobalMeanBaseline, BiasedBaseline, MostPopularRecommender
_, movies, b = load_or_preprocess()
for name, m in [('GlobalMean', GlobalMeanBaseline().fit(b.train)),
                ('UserItemBias', BiasedBaseline().fit(b.train))]:
    print(name, rating_metrics_on_test(m, b.test_warm))
print('Popular', topk_metrics_on_test(MostPopularRecommender().fit(b.train), b.train, b.test_warm))
"
```

Or run full Exp1 and read rows `GlobalMean`, `UserItemBias`, `Popular` in `results/exp1_results.csv`.

### Hyperparameters

| Model | Parameter | Value | Location |
|-------|-----------|------:|----------|
| User/item bias | Shrinkage `reg` | 5.0 | `BiasedBaseline(reg=5.0)` in `baselines.py` |

### Results (Exp1, full train)

| Method | RMSE | MAE | NDCG@10 | Precision@10 | Recall@10 | Train (s) |
|--------|-----:|----:|--------:|-------------:|----------:|----------:|
| GlobalMean | 1.110 | 0.842 | — | — | — | ~0.000 |
| UserItemBias | **0.937** | **0.730** | — | — | — | ~0.006 |
| Popular | — | — | **0.100** | **0.050** | **0.051** | ~0.003 |

### Results (Exp2 — scaling)

| Train % | Train rows | UserItemBias RMSE | UserItemBias MAE | Popular NDCG@10 |
|--------:|-----------:|------------------:|-----------------:|----------------:|
| 10% | 7,201 | 1.107 | 0.834 | *(no Top-K users)* |
| 25% | 18,003 | 1.117 | 0.832 | 0.000 |
| 50% | 36,006 | 1.034 | 0.789 | 0.000 |
| 100% | 72,012 | **0.937** | **0.730** | **0.100** |

At 10–50% train, chronological subsampling leaves **few test users in train**, so Popular Top-K is 0 or not evaluable; at 100% train, bias RMSE improves clearly.

### Strengths and limitations

- **Strengths:** Fast, interpretable, strong bias baseline for RMSE; Popular is a tough Top-K baseline on head items.
- **Limitations:** No personalization beyond one bias per user/item; Popular ignores taste and cannot score cold-start items by CF.

---

# Part 2 — Neighborhood collaborative filtering

**Owner:** *Member 2*

### Idea

Users who agreed in the past may agree again (**user-based kNN**), or similar movies are rated similarly (**item-based kNN**). We use **cosine similarity** on the rating matrix and predict from the **K nearest neighbors** (weighted average).

### Code

- `src/models/knn.py` — `UserKNN`, `ItemKNN`
- Similarity: `src/models/knn.py` (`_cosine_similarity_sparse`)
- Matrix layout: `src/matrices.py`
- Exp1 rows: `UserKNN`, `ItemKNN`, `UserKNN_topk`, `ItemKNN_topk`

### Run / inspect this part only

```bash
PYTHONPATH=. python3 -c "
from src.experiment.common import load_or_preprocess, rating_metrics_on_test, topk_metrics_on_test
from src.models.knn import UserKNN, ItemKNN
_, _, b = load_or_preprocess()
uk = UserKNN().fit(b.train); ik = ItemKNN().fit(b.train)
print('UserKNN', rating_metrics_on_test(uk, b.test_warm))
print('ItemKNN', rating_metrics_on_test(ik, b.test_warm))
print('UserKNN_topk', topk_metrics_on_test(uk, b.train, b.test_warm))
print('ItemKNN_topk', topk_metrics_on_test(ik, b.train, b.test_warm))
"
```

**Note:** Item similarity is **O(n_items²)** in memory/time; fine for `ratings_small`, not for full 45k movies without subsampling.

### Hyperparameters

| Parameter | Value | `src/config.py` |
|-----------|------:|-----------------|
| `KNN_NEIGHBORS` | 40 | `KNN_NEIGHBORS` |
| Minimum common ratings (user kNN) | 1 | `UserKNN(min_common=1)` |

### Results (Exp1)

| Method | RMSE | MAE | NDCG@10 | Precision@10 | Recall@10 | Train (s) |
|--------|-----:|----:|--------:|-------------:|----------:|----------:|
| UserKNN (rating) | 1.084 | 0.810 | — | — | — | ~0.028 |
| ItemKNN (rating) | 0.991 | 0.799 | — | — | — | ~0.311 |
| UserKNN_topk | — | — | **0.182** | 0.040 | 0.041 | (same fit) |
| ItemKNN_topk | — | — | 0.000 | 0.000 | 0.000 | (same fit) |

User-based Top-K reaches the **best NDCG@10 among CF rankers** here; item-based Top-K hits **no ground-truth movies** on this split (still reasonable RMSE for rating).

### Results (Exp2)

kNN is **not** re-run in Exp2 (runtime of item similarity); see Part 1 and Part 3 for scaling curves.

### Strengths and limitations

- **Strengths:** No training loop; easy to explain; user-kNN Top-K can rank well for active users.
- **Limitations:** Sparse matrix → weak neighbors; user-kNN costly with many users; item-kNN memory-heavy; poor cold-start.

---

# Part 3 — Matrix factorization

**Owner:** *Member 3*

### Idea

Learn **latent vectors** for users and movies:

- **SVD / biased matrix factorization (SGD)** — minimize squared error on observed ratings (rating task).
- **ALS (implicit)** — treat rated movies as preferences with **confidence** `1 + α × rating`; alternating least squares for Top-K scores.

### Code

- `src/models/svd.py` — `MatrixFactorizationSVD`
- `src/models/als.py` — `ImplicitALS`
- Exp1: `SVD`, `SVD_topk`, `ALS`
- Exp2: `SVD` (rating), `ALS` (Top-K)

### Run / inspect this part only

```bash
PYTHONPATH=. python3 -c "
from src.experiment.common import load_or_preprocess, rating_metrics_on_test, topk_metrics_on_test
from src.models.svd import MatrixFactorizationSVD
from src.models.als import ImplicitALS
_, _, b = load_or_preprocess()
svd = MatrixFactorizationSVD().fit(b.train)
als = ImplicitALS().fit(b.train)
print('SVD', rating_metrics_on_test(svd, b.test_warm))
print('SVD_topk', topk_metrics_on_test(svd, b.train, b.test_warm))
print('ALS_topk', topk_metrics_on_test(als, b.train, b.test_warm))
"
```

### Hyperparameters

| Model | Parameter | Value | Config key |
|-------|-----------|------:|------------|
| SVD | Latent dim | 40 | `SVD_LATENT_DIM` |
| SVD | Epochs | 25 | `SVD_EPOCHS` |
| SVD | Learning rate | 0.01 | `SVD_LR` |
| SVD | L2 reg | 0.02 | `SVD_REG` |
| ALS | Latent dim | 40 | `ALS_LATENT_DIM` |
| ALS | Iterations | 15 | `ALS_ITERATIONS` |
| ALS | L2 reg | 0.1 | `ALS_REG` |
| ALS | Confidence α | 40.0 | `ALS_ALPHA` |

### Results (Exp1)

| Method | RMSE | MAE | NDCG@10 | Precision@10 | Recall@10 | Train (s) |
|--------|-----:|----:|--------:|-------------:|----------:|----------:|
| SVD (rating) | **0.951** | **0.721** | — | — | — | ~15.3 |
| SVD_topk | — | — | 0.092 | 0.025 | 0.029 | (same fit) |
| ALS (Top-K) | — | — | 0.000 | 0.000 | 0.000 | ~13.4 |

**SVD RMSE ~0.95** matches the project expectation (~0.85–0.95 depending on filter/split). **ALS does not beat Popular** on Top-K here: implicit factors optimize reconstruction, while the tiny warm test set and head-item ground truth favor popularity.

### Results (Exp2)

| Train % | Rows | SVD RMSE | SVD MAE | SVD train (s) | ALS NDCG@10 | ALS train (s) |
|--------:|-----:|---------:|--------:|--------------:|------------:|--------------:|
| 10% | 7,201 | 1.112 | 0.843 | 1.49 | — | 1.11 |
| 25% | 18,003 | 1.127 | 0.854 | 3.71 | 0.000 | 3.49 |
| 50% | 36,006 | 1.110 | 0.843 | 7.53 | 0.000 | 6.29 |
| 100% | 72,012 | **0.951** | **0.721** | 15.08 | 0.000 | 13.36 |

Rating quality improves at **100%** train; ALS Top-K stays at zero overlap on this eval.

### Strengths and limitations

- **Strengths:** Scales better than dense kNN; SVD gives the **best RMSE** in Exp1; ALS handles implicit-style feedback.
- **Limitations:** SGD needs tuning; ALS training is slower than baselines; both struggle on **noisy Top-K** with 20 test users; cold items/users still impossible without side information.

---

# Part 4 — Content-based filtering

**Owner:** *Member 4*

### Idea

Represent each movie as **text**: genres, overview, keywords, top cast, director. **TF-IDF** vectors measure similarity. For each user, build a profile from **highly rated** movies (rating ≥ 4), then recommend unseen movies with highest cosine similarity to that profile.

### Code

- Text building: `src/data/preprocess.py` (`build_movie_content_table`)
- Model: `src/models/content.py` — `ContentBasedRecommender`
- Exp1 row: `ContentTFIDF`
- Demo: `src/demo.py` (ALS + content Top-10)

### Run / inspect this part only

```bash
PYTHONPATH=. python3 -c "
from src.experiment.common import load_or_preprocess, topk_metrics_on_test
from src.models.content import ContentBasedRecommender
_, movies, b = load_or_preprocess()
cb = ContentBasedRecommender().fit(movies, b.train)
print(topk_metrics_on_test(cb, b.train, b.test_warm))
"

# Or CLI demo with titles
PYTHONPATH=. python3 -m src.demo --user-id 297
```

### Hyperparameters

| Parameter | Value | Location |
|-----------|------:|----------|
| `HIGH_RATING_THRESHOLD` | 4.0 | `src/config.py` |
| Max liked movies in profile | 10 | `content.py` (`liked[:10]`) |
| TF-IDF `max_features` | 20,000 | `ContentBasedRecommender(max_features=20000)` |
| Stop words | English | `TfidfVectorizer` |

### Results (Exp1)

| Method | NDCG@10 | Precision@10 | Recall@10 | NDCG@20 | Train (s) |
|--------|--------:|-------------:|----------:|--------:|----------:|
| ContentTFIDF | 0.049 | 0.010 | 0.012 | 0.049 | ~0.232 |

Below Popular and user-kNN Top-K on this split, but content can still suggest **semantically similar** titles independent of crowd ratings.

### Results (Exp2)

Content-based model is **not** included in Exp2 (scaling experiment focuses on CF baselines / SVD / ALS / Popular).

### Strengths and limitations

- **Strengths:** Works for **new movies** with metadata only; interpretable (“similar plot/genre”); no crowd needed at recommend time.
- **Limitations:** Lexical overlap ≠ user taste; cold users with no high ratings get empty lists; metadata quality and language bias; weaker metrics than popularity on our small Top-K test.

---

## Combined results (Exp1)

Full CSV: `results/exp1_results.csv` · Summary: `results/exp1_results.md`

| method | type | RMSE | MAE | NDCG@10 | P@10 | R@10 |
|--------|------|-----:|----:|--------:|-----:|-----:|
| GlobalMean | rating | 1.110 | 0.842 | | | |
| UserItemBias | rating | 0.937 | 0.730 | | | |
| UserKNN | rating | 1.084 | 0.810 | | | |
| ItemKNN | rating | 0.991 | 0.799 | | | |
| **SVD** | rating | **0.951** | **0.721** | | | |
| Popular | topk | | | **0.100** | 0.050 | 0.051 |
| ALS | topk | | | 0.000 | 0.000 | 0.000 |
| ContentTFIDF | topk | | | 0.049 | 0.010 | 0.012 |
| UserKNN_topk | topk | | | 0.182 | 0.040 | 0.041 |
| ItemKNN_topk | topk | | | 0.000 | 0.000 | 0.000 |
| SVD_topk | topk | | | 0.092 | 0.025 | 0.029 |

**Takeaway:** Best **rating** error: SVD and user/item bias. Best **NDCG@10** among tested rankers: **UserKNN_topk** (0.182), then Popular (0.100). Treat Top-K ordering as indicative only (20 warm users).

---

## Exp2 summary and plots

CSV: `results/exp2_results.csv` · Markdown: `results/exp2_results.md`

- Vary **chronological** train fraction: **10%, 25%, 50%, 100%** of train; **test fixed**.
- Models: **UserItemBias**, **SVD** (RMSE/MAE), **Popular**, **ALS** (Top-K metrics).
- Training time grows with data size (see `results/exp2_training_time.png`).
- RMSE/MAE vs train fraction: `results/exp2_plots.png`.

At **100%** train, SVD reaches **RMSE 0.951**; smaller fractions worsen RMSE because many test users never appear in the partial train matrix.

---

## Skipped and future work

| Item | Status |
|------|--------|
| **Neural Collaborative Filtering (NCF)** | Not implemented (proposal nice-to-have) |
| **Hybrid CF + content** | Not implemented |
| Full **`ratings.csv`** (~26M) | Optional; download script skips by default |
| **Reinforcement learning** recommender | Survey only (Afsar et al.); no code |
| Hyperparameter search on per-user val | Structure in `split.py`; results use defaults |

---

## References

1. Vũ Hữu Tiệp — Neighborhood-Based Collaborative Filtering (Machine Learning cơ bản).  
2. Viblo — Content-based Filtering (overview).  
3. M. M. Afsar et al. — *Reinforcement Learning based Recommender Systems: A Survey* (arXiv:2101.06286, 2021).  
4. A. Zhang et al. — *Dive into Deep Learning*, Recommender Systems chapter (https://www.d2l.ai/chapter_recommender-systems/).  
5. R. Banik — The Movies Dataset (Kaggle).  
6. Y. Koren, R. Bell, C. Volinsky — Matrix Factorization Techniques for Recommender Systems (*IEEE Computer*, 2009).

---

## Group 19

Project proposal: *Movie Recommender System* (Web Mining, October 2026). Replace *Member 1–4* placeholders with your names in the written report.