"""
step3_train.py  -  TRAIN CODE: compare classifiers with patient-wise
                   cross-validation, tune their hyper-parameters, pick the
                   best one and save it.
Owner: BILAL  (GitHub Step 5)

Pipeline for every model:
    raw features -> [impute -> scale / one-hot] -> classifier
Validation:
    StratifiedGroupKFold(5) on Train.csv, groups = patient ID
    -> validation patients are never seen during training of that fold.
Tuning:
    GridSearchCV tries every hyper-parameter combination and keeps the one
    with the best mean macro-F1 across the 5 folds.
Model selection:
    The model with the highest mean CV macro-F1 is chosen.
    The test set is NOT used for choosing (it is only used in step4_test.py).

Outputs:
    models/best_model.joblib        <- best checkpoint (preprocessing + model)
    models/model_metadata.json      <- feature info used by the GUI
    models/all_models/*.joblib      <- every tuned model (for step4_test.py)
    outputs/results/cv_results.csv  <- comparison table
    outputs/figures/evaluation/cv_*.png, learning_curve.png

Run:  python step3_train.py          (full grids)
      python step3_train.py --fast   (quick check, small grids)
"""
import argparse
import json
import os
import re
import time
import warnings
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, learning_curve

import config
from src.data_utils import detect_id_column, get_xy_groups, select_features
from src.metrics import CV_SCORING, ordered_classes
from src.models import get_models
from src.preprocessing import build_pipeline

# hide harmless library warnings, also inside parallel worker processes
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")
METRICS = list(CV_SCORING.keys())


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_metadata(train_df, X, info, id_col, classes, best_name, best_params,
                   cv_row):
    """Everything the GUI needs to build the input form."""
    numeric = []
    for c in info["numeric"]:
        s = X[c].dropna()
        uniq = sorted(s.unique().tolist())
        is_int = bool(np.all(np.mod(s, 1) == 0)) if len(s) else False
        numeric.append({
            "name": c,
            "min": float(s.min()), "max": float(s.max()),
            "median": float(s.median()),
            "is_binary": len(uniq) <= 2 and set(uniq) <= {0, 1},
            "is_integer": is_int,
            "values": [float(v) for v in uniq] if len(uniq) <= 10 else None,
        })
    categorical = []
    for c in info["categorical"]:
        s = X[c].dropna().astype(str)
        categorical.append({
            "name": c,
            "categories": sorted(s.unique().tolist()),
            "most_frequent": s.mode().iloc[0] if len(s) else "",
        })
    return {
        "model_name": best_name,
        "best_params": {k.replace("model__", "").replace("estimator__", ""): str(v)
                        for k, v in best_params.items()},
        "target": config.TARGET_COL,
        "classes": list(classes),
        "id_column": id_col,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "log_features": info["log"],
        "dropped_columns": info["dropped"],
        "cv_scores": {k: float(v) for k, v in cv_row.items()
                      if isinstance(v, (int, float, np.floating))},
        "n_train_rows": int(len(train_df)),
        "n_train_patients": int(train_df[id_col].nunique()),
        "sklearn_version": sklearn.__version__,
        "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def plot_cv_comparison(cv_df, fold_scores):
    order = cv_df.sort_values("f1_macro_mean", ascending=True)["model"].tolist()

    # (a) grouped bar chart of the main metrics
    show = ["accuracy", "balanced_accuracy", "f1_macro"]
    long = pd.concat([
        pd.DataFrame({"model": cv_df["model"], "metric": m,
                      "mean": cv_df[f"{m}_mean"], "std": cv_df[f"{m}_std"]})
        for m in show])
    fig, ax = plt.subplots(figsize=(9, 0.75 * len(order) + 1.5))
    colors = sns.color_palette("Set2", len(show))
    h = 0.8 / len(show)
    y = np.arange(len(order))
    for i, m in enumerate(show):
        d = long[long.metric == m].set_index("model").loc[order]
        ax.barh(y + i * h - 0.4 + h / 2, d["mean"], height=h, xerr=d["std"],
                color=colors[i], label=m.replace("_", " "), capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score (mean ± std over 5 patient-wise folds)")
    ax.set_title("Cross-validation comparison of classifiers")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(config.EVAL_FIG_DIR / "cv_model_comparison.png", dpi=150)
    plt.close(fig)

    # (b) boxplot of macro-F1 across folds (shows stability)
    fs = pd.DataFrame([{"model": m, "f1_macro": s}
                       for m, scores in fold_scores.items() for s in scores])
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(order) + 1.5))
    sns.boxplot(data=fs, y="model", x="f1_macro", order=order[::-1],
                hue="model", palette="Set3", legend=False, ax=ax)
    sns.stripplot(data=fs, y="model", x="f1_macro", order=order[::-1],
                  color="black", size=4, ax=ax)
    ax.set_title("Macro-F1 per CV fold (spread = stability)")
    ax.set_xlabel("Macro-F1")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(config.EVAL_FIG_DIR / "cv_f1_boxplot.png", dpi=150)
    plt.close(fig)

    # (c) train vs validation macro-F1 (over-fitting check)
    d = cv_df.set_index("model").loc[order]
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(order) + 1.5))
    ax.barh(y - 0.2, d["train_f1_macro_mean"], height=0.4, label="Train",
            color="#4C72B0")
    ax.barh(y + 0.2, d["f1_macro_mean"], height=0.4, label="Validation (CV)",
            color="#DD8452")
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Macro-F1")
    ax.set_title("Train vs validation macro-F1 (big gap = over-fitting)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(config.EVAL_FIG_DIR / "cv_train_vs_val.png", dpi=150)
    plt.close(fig)


def plot_learning_curve(pipe, X, y, groups, cv, name):
    sizes, tr, va = learning_curve(
        pipe, X, y, groups=groups, cv=cv, scoring=CV_SCORING["f1_macro"],
        train_sizes=np.linspace(0.1, 1.0, 4), n_jobs=-1, shuffle=True,
        random_state=config.RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for scores, lab, col in [(tr, "Training", "#4C72B0"),
                             (va, "Validation (CV)", "#DD8452")]:
        mu, sd = scores.mean(1), scores.std(1)
        ax.plot(sizes, mu, "o-", color=col, label=lab)
        ax.fill_between(sizes, mu - sd, mu + sd, color=col, alpha=0.15)
    ax.set_xlabel("Number of training records")
    ax.set_ylabel("Macro-F1")
    ax.set_title(f"Learning curve - {name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.EVAL_FIG_DIR / "learning_curve_best_model.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true",
                        help="small grids for a quick test run")
    args = parser.parse_args()
    config.ensure_dirs()

    # ---------- 1. data ----------
    train_df = pd.read_csv(config.TRAIN_CSV)
    id_col = detect_id_column(train_df)
    info = select_features(train_df, id_col)
    X, y, groups = get_xy_groups(train_df, info, id_col)
    classes = ordered_classes(np.unique(y))
    print(f"[train] X shape {X.shape}, classes {classes}, "
          f"{len(np.unique(groups))} patients")

    cv = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True,
                              random_state=config.RANDOM_STATE)

    # ---------- 2. tune + cross-validate every model ----------
    rows, fold_scores, fitted = [], {}, {}
    for name, (estimator, grid) in get_models(fast=args.fast).items():
        t0 = time.time()
        pipe = build_pipeline(estimator, info["numeric"], info["categorical"],
                              info["log"])
        search = GridSearchCV(pipe, param_grid=grid, scoring=CV_SCORING,
                              refit=config.PRIMARY_METRIC, cv=cv, n_jobs=-1,
                              return_train_score=True, error_score="raise")
        search.fit(X, y, groups=groups)
        secs = time.time() - t0
        r = search.cv_results_
        i = search.best_index_

        row = {"model": name}
        for m in METRICS:
            row[f"{m}_mean"] = r[f"mean_test_{m}"][i]
            row[f"{m}_std"] = r[f"std_test_{m}"][i]
        row["train_f1_macro_mean"] = r["mean_train_f1_macro"][i]
        row["n_candidates"] = len(r["params"])
        row["tuning_time_s"] = round(secs, 1)
        row["best_params"] = json.dumps(
            {k.replace("model__", "").replace("estimator__", ""): str(v)
             for k, v in search.best_params_.items()})
        rows.append(row)
        fold_scores[name] = [r[f"split{k}_test_f1_macro"][i]
                             for k in range(config.CV_FOLDS)]
        fitted[name] = search
        joblib.dump(search.best_estimator_,
                    config.ALL_MODELS_DIR / f"{slug(name)}.joblib", compress=3)
        print(f"[train] {name:<26} CV macro-F1 = {row['f1_macro_mean']:.4f} "
              f"± {row['f1_macro_std']:.4f} | bal.acc = "
              f"{row['balanced_accuracy_mean']:.4f} | {secs:.1f}s | "
              f"{row['best_params']}")

    cv_df = pd.DataFrame(rows).sort_values(
        ["f1_macro_mean", "balanced_accuracy_mean"], ascending=False)
    cv_df.to_csv(config.RESULTS_DIR / "cv_results.csv", index=False)

    # ---------- 3. choose the best model (never the baseline) ----------
    candidates = cv_df[~cv_df["model"].str.startswith("Baseline")]
    best_row = candidates.iloc[0]
    best_name = best_row["model"]
    best_search = fitted[best_name]
    print(f"\n[train] BEST MODEL: {best_name}  (CV macro-F1 "
          f"{best_row['f1_macro_mean']:.4f} ± {best_row['f1_macro_std']:.4f})")

    # GridSearchCV already re-trained the best settings on ALL training data
    joblib.dump(best_search.best_estimator_, config.BEST_MODEL_PATH, compress=3)
    meta = build_metadata(train_df, X, info, id_col, classes, best_name,
                          best_search.best_params_,
                          {k: best_row[k] for k in best_row.index
                           if k.endswith("_mean") or k.endswith("_std")})
    with open(config.METADATA_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[train] saved checkpoint -> {config.BEST_MODEL_PATH.relative_to(config.ROOT_DIR)}")
    print(f"[train] saved metadata   -> {config.METADATA_PATH.relative_to(config.ROOT_DIR)}")

    # ---------- 4. plots ----------
    plot_cv_comparison(cv_df, fold_scores)
    plot_learning_curve(best_search.best_estimator_, X, y, groups, cv, best_name)
    print("[train] figures saved in outputs/figures/evaluation/")

    show_cols = ["model", "f1_macro_mean", "f1_macro_std",
                 "balanced_accuracy_mean", "accuracy_mean", "train_f1_macro_mean"]
    print("\n" + cv_df[show_cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()