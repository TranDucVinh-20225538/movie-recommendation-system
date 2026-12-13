from __future__ import annotations

from pathlib import Path

# Reproducibility
RANDOM_SEED = 42

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# Preprocessing
MIN_USER_RATINGS = 5
MIN_ITEM_RATINGS = 5
HIGH_RATING_THRESHOLD = 4.0  # for content-based user profile (liked movies)

# Split
TRAIN_FRAC = 0.8
VAL_FRAC_PER_USER = 0.8  # temporal inside train

# Evaluation
TOP_K_LIST = (5, 10, 20)
GROUND_TRUTH_M = 10
MIN_TEST_INTERACTIONS_FOR_TOPK = 1  # need at least 1 test item; ideal M=10

# Model defaults (tuned on per-user val when scripts run tune=True)
KNN_NEIGHBORS = 40
SVD_LATENT_DIM = 40
SVD_EPOCHS = 25
SVD_LR = 0.01
SVD_REG = 0.02
ALS_LATENT_DIM = 40
ALS_REG = 0.1
ALS_ITERATIONS = 15
ALS_ALPHA = 40.0  # confidence scaling for implicit feedback

# Exp2 train fractions
EXP2_TRAIN_FRACTIONS = (0.10, 0.25, 0.50, 1.00)