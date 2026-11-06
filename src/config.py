"""Project-wide constants: paths, seed, split fractions, cost assumptions."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_ARFF = RAW_DIR / "creditcard.arff"
RAW_PARQUET = RAW_DIR / "creditcard.parquet"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"

# OpenML dataset 1597 ("creditcard", ULB Machine Learning Group, Dal Pozzolo et al. 2015)
OPENML_ID = 1597
ARFF_URL = "https://openml.org/data/v1/download/1673544/creditcard.arff"
PARQUET_URL = "https://data.openml.org/datasets/0000/1597/dataset_1597.pq"
ARFF_MD5 = "178bcf9bb1f31a3dfe12d0e577884add"  # published by the OpenML API
EXPECTED_ROWS = 284_807
EXPECTED_FRAUDS = 492

TARGET = "Class"
PCA_COLS = [f"V{i}" for i in range(1, 29)]
RAW_COLS = ["Time", *PCA_COLS, "Amount", TARGET]

# Chronological split on `Time` (fractions of rows after de-duplication)
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15  # test = remaining 0.15

# Cost model (EUR). Every alert is reviewed by an analyst at a fixed cost;
# a missed fraud (FN) loses the full transaction amount; a caught fraud is
# assumed fully recovered/blocked.
REVIEW_COST = 5.0

N_BOOTSTRAP = 1000
