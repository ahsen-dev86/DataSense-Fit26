"""Fixed experimental parameters.

Every number here is held constant across NET, SEN, FUSED and across every
value of k. The ablation is only interpretable if the model stays fixed while
the input changes, so nothing in this file should be tuned per condition.
"""
from pathlib import Path
import os

# ---------------------------------------------------------------- paths
# Override with DATASENSE_DIR, e.g. on Colab:
#   os.environ["DATASENSE_DIR"] = "/content/drive/MyDrive/fit26_datasense"
BASE = Path(os.environ.get("DATASENSE_DIR", "./data"))

PARQUET = BASE / "datasense_w10.parquet"
PARTITION = BASE / "feature_partition_w10.json"
PUBLISHERS = BASE / "publisher_devices.json"

RESULTS = Path(__file__).resolve().parent.parent / "results"
FIGURES = Path(__file__).resolve().parent.parent / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# ---------------------------------------------------------------- model
WINDOW_SECONDS = 10

XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.9,
    colsample_bytree=0.9,
    tree_method="hist",
    device="cpu",
    random_state=42,
    n_jobs=-1,
    objective="multi:softmax",
)

# ---------------------------------------------------------------- protocol
SEEDS = (42, 43, 44)          # 3 repeats x 5 folds = 15 folds
N_FOLDS = 5
K_GRID = [5, 10, 15, 20, 30, 64]
K_STAR = 15

SHAP_SUBSAMPLE = 2000         # stratified rows, drawn from the TRAINING fold only
EQUIVALENCE_MARGIN = 0.005    # macro-F1, declared before running TOST
N_BOOTSTRAP = 10_000
TIMING_REPEATS = 10           # per arm, per interleaved pass

GROUP_COLUMN = "label4"       # label3 is NOT cleanly nested - see README
LABEL_COLUMN = "label2"
BENIGN_LABEL = "benign"
