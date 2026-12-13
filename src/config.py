import os
from pathlib import Path

DATA_DIR = Path(os.getenv("RANK_DATA", "data"))
CACHE_DIR = Path(os.getenv("RANK_CACHE", "cache"))
OUTPUT_DIR = Path(os.getenv("RANK_OUT", "output"))

TRAIN_DAYS = (0, 1, 2, 3, 4)
TEST_DAYS = (8, 9, 10, 11, 12)
ALL_DAYS = TRAIN_DAYS + TEST_DAYS

# (val_day, n_train_days), один день пропускаем из-за 24ч окна таргета
VAL_FOLDS = [(2, 1), (3, 2), (4, 3)]
VAL_SEEDS = (42, 71, 172)
VAL_MODES = tuple(f"3_{s}" for s in VAL_SEEDS)

THREADS = int(os.getenv("RANK_THREADS", "5"))

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("POLARS_MAX_THREADS", str(THREADS))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
