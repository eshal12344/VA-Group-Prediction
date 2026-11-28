"""
src/data_utils.py  -  Loading, cleaning and feature selection helpers.
Owner: BILAL

Used by: step1_split_data.py, step2_eda.py, step3_train.py, step4_test.py
"""
import re
import numpy as np
import pandas as pd

import config

MISSING_TOKENS = ["", " ", "NA", "N/A", "na", "n/a", "NaN", "nan", "null",
                  "NULL", "None", "none", "?", "-", "--"]


# ----------------------------------------------------------------------------
# 1. Loading
# ----------------------------------------------------------------------------
def find_raw_file():
    """Return the first .csv / .xlsx / .xls file inside data/raw/."""
    files = sorted(
        [p for p in config.RAW_DIR.iterdir()
         if p.suffix.lower() in (".csv", ".xlsx", ".xls")]
    ) if config.RAW_DIR.exists() else []
    if not files:
        raise FileNotFoundError(
            f"No dataset found. Put the dataset file (.csv or .xlsx) inside: "
            f"{config.RAW_DIR}"
        )
    return files[0]


def load_raw():
    path = find_raw_file()
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, na_values=MISSING_TOKENS)
    else:
        df = pd.read_excel(path, na_values=MISSING_TOKENS)
    print(f"[load] {path.name}: {df.shape[0]} rows x {df.shape[1]} columns")
    return df


# ----------------------------------------------------------------------------
# 2. Cleaning
# ----------------------------------------------------------------------------
def clean_dataframe(df, verbose=True):
    """Basic cleaning that does NOT learn anything from the data
    (so it is safe to apply before the train/test split)."""
    df = df.copy()
    log = []

    # tidy column names
    df.columns = [str(c).strip() for c in df.columns]

    # drop 'Unnamed: 0' style index columns that come from saved CSVs
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)
        log.append(f"dropped index columns {unnamed}")

    # strip spaces inside text cells and turn missing tokens into NaN
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype("string").str.strip()
        df[c] = df[c].replace({t: pd.NA for t in MISSING_TOKENS})
        df[c] = df[c].astype("object")

    # completely empty rows / columns
    n0 = len(df)
    df = df.dropna(how="all")
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        log.append(f"dropped empty columns {empty_cols}")
    if len(df) < n0:
        log.append(f"dropped {n0 - len(df)} completely empty rows")

    # the target must exist
    if config.TARGET_COL not in df.columns:
        raise KeyError(
            f"Target column '{config.TARGET_COL}' not found. Columns are: "
            f"{list(df.columns)}. Fix TARGET_COL in config.py"
        )
    n0 = len(df)
    df = df[df[config.TARGET_COL].notna()]
    if len(df) < n0:
        log.append(f"dropped {n0 - len(df)} rows with missing target")
    df[config.TARGET_COL] = df[config.TARGET_COL].astype(str).str.strip()

    # visits without any OCT measurement (no retinal information at all)
    oct_cols = [c for c in config.DROP_IF_ALL_MISSING if c in df.columns]
    if oct_cols:
        n0 = len(df)
        df = df[~df[oct_cols].isna().all(axis=1)]
        if len(df) < n0:
            log.append(f"dropped {n0 - len(df)} rows with no OCT measurements")

    # exact duplicate rows
    n0 = len(df)
    df = df.drop_duplicates()
    if len(df) < n0:
        log.append(f"dropped {n0 - len(df)} exact duplicate rows")

    df = df.reset_index(drop=True)
    if verbose:
        for line in log:
            print("[clean]", line)
        print(f"[clean] final shape: {df.shape}")
    return df


def detect_id_column(df):
    """Find the patient ID column (needed for the patient-wise split)."""
    if config.ID_COL:
        if config.ID_COL not in df.columns:
            raise KeyError(f"ID_COL '{config.ID_COL}' not in dataset")
        return config.ID_COL
    lower = {c.lower().replace(" ", "_"): c for c in df.columns}
    for cand in config.ID_CANDIDATES:
        key = cand.lower().replace(" ", "_")
        if key in lower:
            return lower[key]
    # fallback: any column whose name contains "patient"
    for c in df.columns:
        if "patient" in c.lower():
            return c
    raise KeyError(
        "Could not find the patient ID column. Set ID_COL in config.py. "
        f"Columns: {list(df.columns)}"
    )


# ----------------------------------------------------------------------------
# 3. Feature selection (which columns the model is allowed to use)
# ----------------------------------------------------------------------------
def _looks_numeric(series, threshold=0.95):
    s = series.dropna()
    if len(s) == 0:
        return False
    conv = pd.to_numeric(s, errors="coerce")
    return conv.notna().mean() >= threshold


def coerce_numeric(df, numeric_cols):
    """Convert numeric columns that were read as text into numbers."""
    df = df.copy()
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def select_features(df, id_col, verbose=True):
    """Decide which columns become model features.

    Returns a dict:
        numeric      -> list of numeric feature names
        categorical  -> list of categorical feature names
        log          -> numeric features that get a log(1 + x) transform
        dropped      -> {column: reason}
    The decision is made on the TRAINING data only.
    """
    dropped = {}
    keep = set(config.FORCE_KEEP_COLS)

    for c in df.columns:
        if c == config.TARGET_COL:
            continue
        if c in keep:
            continue
        if c == id_col:
            dropped[c] = "patient identifier (used only for grouping)"
        elif c in config.EXTRA_DROP_COLS:
            dropped[c] = "manually excluded in config.py"
        elif re.search(config.LEAKAGE_REGEX, c):
            dropped[c] = "target leakage (directly encodes visual acuity)"

    candidates = [c for c in df.columns
                  if c != config.TARGET_COL and c not in dropped]

    numeric, categorical = [], []
    for c in candidates:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            dropped[c] = "date/time column"
            continue
        if s.nunique(dropna=True) <= 1 and c not in keep:
            dropped[c] = "constant column (no information)"
            continue
        if pd.api.types.is_numeric_dtype(s) or _looks_numeric(s):
            numeric.append(c)
        else:
            n_levels = s.nunique(dropna=True)
            if n_levels > config.MAX_CATEGORY_LEVELS and c not in keep:
                dropped[c] = (f"text column with {n_levels} unique values "
                              f"(identifier/free text)")
            else:
                categorical.append(c)

    # strongly right-skewed, non-negative numeric features -> log(1 + x)
    log_cols = []
    for c in numeric:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s) and s.min() >= 0 and s.skew() > config.SKEW_THRESHOLD:
            log_cols.append(c)

    if verbose:
        print(f"[features] numeric ({len(numeric)}): {numeric}")
        print(f"[features]   of which log-transformed ({len(log_cols)}): {log_cols}")
        print(f"[features] categorical ({len(categorical)}): {categorical}")
        for c, r in dropped.items():
            print(f"[features] DROPPED '{c}': {r}")
    return {"numeric": numeric, "categorical": categorical,
            "log": log_cols, "dropped": dropped}


def get_xy_groups(df, feature_info, id_col):
    """Split a dataframe into X (features), y (target) and groups (patient)."""
    cols = feature_info["numeric"] + feature_info["categorical"]
    X = coerce_numeric(df[cols], feature_info["numeric"])
    for c in feature_info["categorical"]:
        X[c] = X[c].astype("object").where(X[c].notna(), np.nan)
        X[c] = X[c].map(lambda v: v if pd.isna(v) else str(v))
    y = df[config.TARGET_COL].astype(str).values
    groups = df[id_col].astype(str).values
    return X, y, groups