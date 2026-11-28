"""
STEP 1  -  Clean the raw dataset and split it PATIENT-WISE into
           data/Train.csv and data/test.csv
Owner: Eshal

Why patient-wise?
  The dataset has many rows (visits / eyes) for the same patient. Rows of
  the same patient are very similar. If one row goes to train and another to
  test, the model can "recognise the patient" instead of learning the pattern,
  and the test score becomes unrealistically high (data leakage).
  So ALL rows of a patient go either to train OR to test - never both.

How?
  StratifiedGroupKFold(n_splits=5): groups = patient ID, and it tries to keep
  the class (grouped_VA) proportions similar in each fold. We take ONE fold
  (= ~20% of patients) as the test set and the remaining 80% as training.

Run:  python step1_split_data.py
"""
import json

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config
from src.data_utils import clean_dataframe, detect_id_column, load_raw


def main():
    config.ensure_dirs()

    # 1) load + clean
    df = load_raw()
    df = clean_dataframe(df)
    id_col = detect_id_column(df)
    print(f"[split] patient ID column: '{id_col}'")
    print(f"[split] {df[id_col].nunique()} unique patients, {len(df)} rows, "
          f"{len(df) / df[id_col].nunique():.2f} rows per patient on average")

    # 2) patient-wise stratified split
    n_splits = int(round(1 / config.TEST_SIZE))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                random_state=config.RANDOM_STATE)
    train_idx, test_idx = next(sgkf.split(df, df[config.TARGET_COL],
                                          groups=df[id_col].astype(str)))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # 3) verify: no patient appears in both sets
    overlap = set(train_df[id_col].astype(str)) & set(test_df[id_col].astype(str))
    assert len(overlap) == 0, f"Patient leakage! {len(overlap)} shared patients"
    print("[split] CHECK PASSED: 0 patients shared between train and test")

    # 4) save
    train_df.to_csv(config.TRAIN_CSV, index=False)
    test_df.to_csv(config.TEST_CSV, index=False)

    # 5) summary
    dist = pd.DataFrame({
        "train_count": train_df[config.TARGET_COL].value_counts(),
        "train_%": (train_df[config.TARGET_COL].value_counts(normalize=True) * 100).round(2),
        "test_count": test_df[config.TARGET_COL].value_counts(),
        "test_%": (test_df[config.TARGET_COL].value_counts(normalize=True) * 100).round(2),
    }).fillna(0)
    dist.index.name = config.TARGET_COL
    dist.to_csv(config.RESULTS_DIR / "split_class_distribution.csv")

    summary = {
        "id_column": id_col,
        "total_rows": int(len(df)),
        "total_patients": int(df[id_col].nunique()),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_patients": int(train_df[id_col].nunique()),
        "test_patients": int(test_df[id_col].nunique()),
        "shared_patients": len(overlap),
        "method": f"StratifiedGroupKFold(n_splits={n_splits}), 1 fold = test",
    }
    with open(config.RESULTS_DIR / "split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[split] Train: {summary['train_rows']} rows / "
          f"{summary['train_patients']} patients -> {config.TRAIN_CSV.name}")
    print(f"[split] Test : {summary['test_rows']} rows / "
          f"{summary['test_patients']} patients -> {config.TEST_CSV.name}")
    print("\nClass distribution:\n", dist.to_string())


if __name__ == "__main__":
    main()