"""
src/preprocessing.py  -  The preprocessing pipeline.
Owner: BILAL

Three groups of columns are processed differently:

  skewed numeric (OCT voxel counts)
      median imputation -> log(1 + x) -> standard scaling
  other numeric (e.g. DaysSinceBaseline)
      median imputation -> standard scaling
  categorical (Eye, Gender, age group, ...)
      most-frequent imputation -> one-hot encoding

Why a Pipeline?
  Imputation values (median / most frequent), scaling statistics (mean, std)
  and one-hot categories are LEARNED from the training folds only. Putting
  them inside a scikit-learn Pipeline guarantees that during cross-validation
  and testing nothing is learned from the validation/test data (no leakage).
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def build_preprocessor(numeric_cols, categorical_cols, log_cols=()):
    log_cols = [c for c in numeric_cols if c in set(log_cols)]
    plain_cols = [c for c in numeric_cols if c not in set(log_cols)]

    log_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        # voxel counts range from 0 to millions -> log squeezes the long tail
        ("log1p", FunctionTransformer(np.log1p)),
        ("scaler", StandardScaler()),
    ])
    numeric_pipe = Pipeline(steps=[
        # missing numbers -> median of the training data (robust to outliers)
        ("imputer", SimpleImputer(strategy="median")),
        # zero mean / unit variance: needed by LR, SVM, KNN and MLP
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline(steps=[
        # missing categories -> most frequent category
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # categories -> 0/1 columns; unseen categories at test time are ignored
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = []
    if log_cols:
        transformers.append(("log_num", log_pipe, log_cols))
    if plain_cols:
        transformers.append(("num", numeric_pipe, plain_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipe, list(categorical_cols)))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_pipeline(model, numeric_cols, categorical_cols, log_cols=()):
    """Preprocessing + classifier in ONE object (this is what gets saved)."""
    return Pipeline(steps=[
        ("preprocess", build_preprocessor(numeric_cols, categorical_cols, log_cols)),
        ("model", model),
    ])