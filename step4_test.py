"""
step4_test.py  -  TEST CODE: evaluate the saved checkpoint (and all other
                  tuned models for comparison) on the held-out,
                  patient-wise test set.
Owner: ESHAL  (GitHub Step 6)

The test patients were never used for training, tuning or model selection,
so these numbers estimate performance on NEW patients.

Outputs (outputs/results/ and outputs/figures/evaluation/):
    test_results.csv                     all models on the test set
    best_model_classification_report.txt per-class precision/recall/F1
    test_model_comparison.png            CV vs test macro-F1 for every model
    confusion_matrix_best_model.png      counts + row-normalised
    confusion_matrices_all_models.png
    roc_curves_best_model.png            one-vs-rest ROC + AUC per class
    pr_curves_best_model.png             precision-recall per class
    feature_importance_best_model.png    permutation importance

Run:  python step4_test.py
"""
import json
import os
import re
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, auc, average_precision_score,
                             classification_report, confusion_matrix,
                             precision_recall_curve, roc_curve)
from sklearn.preprocessing import label_binarize

import config
from src.data_utils import clean_dataframe, get_xy_groups
from src.metrics import CV_SCORING, compute_metrics

# hide harmless library warnings, also inside parallel worker processes
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_feature_info(meta):
    return {"numeric": [f["name"] for f in meta["numeric_features"]],
            "categorical": [f["name"] for f in meta["categorical_features"]],
            "log": meta.get("log_features", []),
            "dropped": meta["dropped_columns"]}


def main():
    config.ensure_dirs()
    if not config.BEST_MODEL_PATH.exists():
        raise FileNotFoundError("Run step3_train.py first (no checkpoint found).")

    meta = json.loads(config.METADATA_PATH.read_text())
    info = load_feature_info(meta)
    classes = meta["classes"]
    best_name = meta["model_name"]

    test_df = clean_dataframe(pd.read_csv(config.TEST_CSV), verbose=False)
    X_test, y_test, _ = get_xy_groups(test_df, info, meta["id_column"])
    print(f"[test] {len(X_test)} test records from "
          f"{test_df[meta['id_column']].nunique()} unseen patients")

    cv_df = pd.read_csv(config.RESULTS_DIR / "cv_results.csv")

    # ---------- 1. every tuned model on the test set ----------
    rows, preds = [], {}
    for name in cv_df["model"]:
        path = (config.BEST_MODEL_PATH if name == best_name
                else config.ALL_MODELS_DIR / f"{slug(name)}.joblib")
        if not path.exists():
            # model file missing (e.g. not pulled from GitHub) -> skip it;
            # the best checkpoint is always evaluated.
            print(f"[test] WARNING: {path.name} not found - skipped")
            continue
        model = joblib.load(path)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        m = compute_metrics(y_test, y_pred, y_proba, list(model.classes_))
        m["model"] = name
        m["cv_f1_macro"] = float(cv_df.loc[cv_df.model == name, "f1_macro_mean"].iloc[0])
        rows.append(m)
        preds[name] = y_pred
    test_res = pd.DataFrame(rows).set_index("model")
    test_res = test_res[["cv_f1_macro"] + [c for c in test_res.columns if c != "cv_f1_macro"]]
    test_res.sort_values("f1_macro", ascending=False).round(4).to_csv(
        config.RESULTS_DIR / "test_results.csv")

    # ---------- 2. the selected checkpoint ----------
    best = joblib.load(config.BEST_MODEL_PATH)
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)
    best_m = compute_metrics(y_test, y_pred, y_proba, list(best.classes_))
    report = classification_report(y_test, y_pred, labels=classes, digits=4,
                                   zero_division=0)
    with open(config.RESULTS_DIR / "best_model_classification_report.txt", "w") as f:
        f.write(f"Best model (chosen by CV macro-F1): {best_name}\n")
        f.write(f"Hyper-parameters: {meta['best_params']}\n\n")
        f.write(report + "\n")
        for k, v in best_m.items():
            f.write(f"{k:>20}: {v:.4f}\n")
    pd.DataFrame(classification_report(y_test, y_pred, labels=classes,
                                       output_dict=True, zero_division=0)).T.round(4) \
        .to_csv(config.RESULTS_DIR / "best_model_classification_report.csv")

    # ---------- 3. figures ----------
    # (a) CV vs test macro-F1 for every model
    order = test_res.sort_values("f1_macro").index.tolist()
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(order) + 1.5))
    ax.barh(y - 0.2, test_res.loc[order, "cv_f1_macro"], 0.4,
            label="Cross-validation (train patients)", color="#4C72B0")
    ax.barh(y + 0.2, test_res.loc[order, "f1_macro"], 0.4,
            label="Test (unseen patients)", color="#DD8452")
    for yi, v in zip(y, test_res.loc[order, "f1_macro"]):
        ax.text(v + 0.01, yi + 0.2, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}  ★" if n == best_name else n for n in order])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Macro-F1")
    ax.set_title("Model comparison: CV vs held-out test (★ = selected model)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(config.EVAL_FIG_DIR / "test_model_comparison.png", dpi=150)
    plt.close(fig)

    # (b) confusion matrix of the best model
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=classes,
                                            cmap="Blues", ax=axes[0], colorbar=False)
    axes[0].set_title("Counts")
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=classes,
                                            normalize="true", values_format=".2f",
                                            cmap="Blues", ax=axes[1], colorbar=False)
    axes[1].set_title("Normalised by true class (= recall)")
    fig.suptitle(f"Confusion matrix on test set - {best_name}")
    fig.tight_layout()
    fig.savefig(config.EVAL_FIG_DIR / "confusion_matrix_best_model.png", dpi=150)
    plt.close(fig)

    # (c) confusion matrices of all models
    names = [n for n in test_res.sort_values("f1_macro", ascending=False).index]
    ncols = 4
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, n in zip(axes, names):
        cm = confusion_matrix(y_test, preds[n], labels=classes, normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                    cbar=False, xticklabels=classes, yticklabels=classes, ax=ax)
        ax.set_title(f"{n}\nmacro-F1={test_res.loc[n, 'f1_macro']:.3f}", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    for ax in axes[len(names):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(config.EVAL_FIG_DIR / "confusion_matrices_all_models.png", dpi=150)
    plt.close(fig)

    # (d) ROC and precision-recall curves (one-vs-rest)
    model_classes = list(best.classes_)
    y_bin = label_binarize(y_test, classes=model_classes)
    if len(model_classes) == 2:
        y_bin = np.hstack([1 - y_bin, y_bin])
    colors = sns.color_palette("Set1", len(model_classes))
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, c in enumerate(model_classes):
        if y_bin[:, k].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, k], y_proba[:, k])
        ax.plot(fpr, tpr, color=colors[k], lw=2, label=f"{c} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves (one-vs-rest) - {best_name}\n"
                 f"macro AUC = {best_m.get('roc_auc_ovr_macro', float('nan')):.3f}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(config.EVAL_FIG_DIR / "roc_curves_best_model.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for k, c in enumerate(model_classes):
        if y_bin[:, k].sum() == 0:
            continue
        p, r, _ = precision_recall_curve(y_bin[:, k], y_proba[:, k])
        ap = average_precision_score(y_bin[:, k], y_proba[:, k])
        ax.plot(r, p, color=colors[k], lw=2, label=f"{c} (AP = {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-recall curves - {best_name}")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(config.EVAL_FIG_DIR / "pr_curves_best_model.png", dpi=150)
    plt.close(fig)

    # (e) permutation feature importance (model-agnostic)
    pi = permutation_importance(best, X_test, y_test,
                                scoring=CV_SCORING["f1_macro"], n_repeats=5,
                                random_state=config.RANDOM_STATE, n_jobs=-1)
    imp = pd.DataFrame({"feature": X_test.columns,
                        "importance_mean": pi.importances_mean,
                        "importance_std": pi.importances_std}) \
        .sort_values("importance_mean", ascending=False)
    imp.round(5).to_csv(config.RESULTS_DIR / "feature_importance.csv", index=False)
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(top) + 1.5))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"],
            color="#55A868", capsize=2)
    ax.set_xlabel("Drop in macro-F1 when the feature is shuffled")
    ax.set_title(f"Permutation feature importance - {best_name}")
    fig.tight_layout()
    fig.savefig(config.EVAL_FIG_DIR / "feature_importance_best_model.png", dpi=150)
    plt.close(fig)

    # ---------- 4. print summary ----------
    print("\n=== ALL MODELS ON THE TEST SET ===")
    cols = ["cv_f1_macro", "accuracy", "precision_macro", "recall_macro",
            "f1_macro", "within_one_group_acc", "roc_auc_ovr_macro"]
    print(test_res.sort_values("f1_macro", ascending=False)[cols].round(4).to_string())
    print(f"\n=== SELECTED MODEL: {best_name} ===")
    print(report)
    for k, v in best_m.items():
        print(f"{k:>20}: {v:.4f}")
    print("\n[test] results -> outputs/results/, figures -> outputs/figures/evaluation/")


if __name__ == "__main__":
    main()