from __future__ import annotations

from pathlib import Path

# Reproducibility
RANDOM_SEED = 42

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# Preprocessing (iterative filter before split)
MIN_USER_RATINGS = 5
MIN_ITEM_RATINGS = 5

# Per-user temporal split: users with fewer ratings stay entirely in train (no test rows).
MIN_USER_RATINGS_FOR_SPLIT = 10

HIGH_RATING_THRESHOLD = 4.0  # relevance variant for Top-K ground truth

# Split
TRAIN_FRAC = 0.8
VAL_FRAC_PER_USER = 0.8  # temporal inside train for tuning

# Evaluation
TOP_K_LIST = (5, 10, 20)
GROUND_TRUTH_M = 10
RECOMMEND_MAX_K = 20

# Model defaults (overridden by src/experiment/tune.py when tuning runs)
KNN_NEIGHBORS = 50
SVD_LATENT_DIM = 50
SVD_EPOCHS = 30
SVD_LR = 0.01
SVD_REG = 0.02
ALS_LATENT_DIM = 64
ALS_REG = 0.08
ALS_ITERATIONS = 20
ALS_ALPHA = 24.0
NCF_GMF_DIM = 32
NCF_MLP_DIM = 32
NCF_MLP_LAYERS = (64, 32, 16)
NCF_DROPOUT = 0.2
NCF_EPOCHS = 8
NCF_RATING_EPOCHS = 6
NCF_BATCH_SIZE = 2048
NCF_LR = 1e-3
NCF_REG = 1e-3
NCF_RATING_REG = 1e-2
NCF_NEGATIVES = 8
NCF_LOSS = "bce"

# Exp2 train fractions (per-user subsample of train interactions)
EXP2_TRAIN_FRACTIONS = (0.10, 0.25, 0.50, 1.00)

# ---------------------------------------------------------------------------
# Full-dataset mode (ratings.csv, ~26M ratings) — see src/full/ and README "Full dataset".
# Results go to results/full/ ; the ratings_small results in results/ are never touched.
# ---------------------------------------------------------------------------
FULL_RESULTS_DIR = RESULTS_DIR / "full"
FULL_MIN_USER_RATINGS = 20
FULL_MIN_ITEM_RATINGS = 20
FULL_TOPK_EVAL_USERS = 10_000  # fixed random subset of test users for Top-K metrics
FULL_THREADS = 4  # CPU threads (BLAS / numba / implicit); keep the machine usable
FULL_ITEMKNN_ITEMS = 5_000  # item-kNN restricted to the N most popular train items
FULL_SVD_EPOCHS = 20
FULL_SVD_LR = 0.007
FULL_SVD_REG = 0.02
FULL_SVD_LR_DECAY = 0.93
