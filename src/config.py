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

# Exp2 train fractions (per-user subsample of train interactions)
EXP2_TRAIN_FRACTIONS = (0.10, 0.25, 0.50, 1.00)