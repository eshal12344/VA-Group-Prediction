"""
config.py  -  Shared settings for the whole project (used by EVERY script).
Owner: shared (Bilal + Eshal)

If your dataset uses different column names, change them HERE only.
"""
import os
# Windows 11 has no "wmic" tool; tell joblib the CPU count directly
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths  (all relative to the project folder, so it works on any computer)
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"                 # put the original dataset file here
TRAIN_CSV = DATA_DIR / "Train.csv"         # created by step1_split_data.py
TEST_CSV = DATA_DIR / "test.csv"           # created by step1_split_data.py

MODELS_DIR = ROOT_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"        # the "best checkpoint"
ALL_MODELS_DIR = MODELS_DIR / "all_models"                # every tuned model
METADATA_PATH = MODELS_DIR / "model_metadata.json"        # info the GUI needs

OUTPUT_DIR = ROOT_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
EDA_FIG_DIR = FIG_DIR / "eda"
EVAL_FIG_DIR = FIG_DIR / "evaluation"
RESULTS_DIR = OUTPUT_DIR / "results"

# ----------------------------------------------------------------------------
# Dataset columns
# ----------------------------------------------------------------------------
TARGET_COL = "grouped_VA"

# grouped_VA classes from WORST to BEST vision (ETDRS letter score groups).
# Used to order plots and to compute "within-one-group" accuracy.
CLASS_ORDER = ["0-35", "36-52", "53-69", "ge70"]

# Patient ID column (all rows of one patient share this ID).
# If set to None, the code auto-detects it from the names below.
ID_COL = "ID"
ID_CANDIDATES = [
    "Patient_ID", "patient_id", "PatientID", "Patient ID", "patient",
    "Patient", "ID", "id", "Subject_ID", "subject_id",
]

# Columns that directly encode visual acuity (e.g. raw BCVA / logMAR) would
# "leak" the answer, because grouped_VA is derived from them. They are
# removed automatically. Names matching this regex (other than the target)
# are treated as leakage.
LEAKAGE_REGEX = r"(?i)(bcva|logmar|snellen|visual[_ ]?acuity|^va$|^va_|_va$)"
EXTRA_DROP_COLS = []          # add any other column names you want removed
FORCE_KEEP_COLS = []          # columns that must NEVER be dropped automatically

# The 8 OCT biomarker columns (voxel counts from the segmentation model).
OCT_COLS = ["Neurosensory", "RPE", "IRF", "SRF", "SHRM",
            "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED"]

# Rows where ALL of these are missing have no OCT scan -> they carry no
# retinal information and are removed.
DROP_IF_ALL_MISSING = OCT_COLS

# Non-negative numeric features whose skewness is above this value get a
# log(1 + x) transform (voxel counts are extremely right-skewed).
SKEW_THRESHOLD = 1.0

# Categorical columns with more unique values than this are treated as
# identifiers / free text and dropped (e.g. file names, dates as text).
MAX_CATEGORY_LEVELS = 30

# ----------------------------------------------------------------------------
# Experiment settings
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20      # 20% of PATIENTS go to the test set
CV_FOLDS = 5          # StratifiedGroupKFold folds (patient-wise)
PRIMARY_METRIC = "f1_macro"   # used to choose the best model


def ensure_dirs():
    for d in [DATA_DIR, RAW_DIR, MODELS_DIR, ALL_MODELS_DIR, OUTPUT_DIR,
              FIG_DIR, EDA_FIG_DIR, EVAL_FIG_DIR, RESULTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)