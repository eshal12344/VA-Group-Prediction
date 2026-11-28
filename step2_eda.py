"""
STEP 2  -  Exploratory Data Analysis (EDA)
Owner: BILAL

What it does (all plots are saved in outputs/figures/eda/):
  01  class distribution of grouped_VA          -> is the data balanced?
  02  missing values per column                 -> do we need imputation?
  03  number of records per patient             -> why we split by patient
  04  continuous features: histograms per class -> which features separate classes
  05  continuous features: boxplots per class   -> outliers + class differences
  06  binary biomarkers: % present per class    -> (only if 0/1 features exist)
  07  categorical features vs class             -> e.g. gender, eye, age group
  08  correlation heatmap                       -> redundant features
  09  train vs test class distribution          -> is the split fair?
  10  raw vs log-transformed voxel counts       -> why we use log(1 + x)
And a text summary: outputs/results/eda_summary.txt

EDA is done on the TRAINING set only, so the test set stays completely unseen.

Run:  python step2_eda.py
"""
import matplotlib
matplotlib.use("Agg")            # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from src.data_utils import coerce_numeric, detect_id_column, select_features

sns.set_theme(style="whitegrid", context="notebook")
DPI = 150


def save(fig, name):
    path = config.EDA_FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[eda] saved {path.relative_to(config.ROOT_DIR)}")


def ordered_classes(labels):
    """Class labels in clinical order: worst vision -> best vision."""
    labels = [str(c) for c in labels]
    if set(labels) <= set(config.CLASS_ORDER):
        return [c for c in config.CLASS_ORDER if c in labels]
    return sorted(labels)


def split_feature_kinds(df, numeric_cols):
    """binary (0/1), discrete (few values) and continuous numeric features."""
    binary, discrete, continuous = [], [], []
    for c in numeric_cols:
        n = df[c].nunique(dropna=True)
        if n <= 2:
            binary.append(c)
        elif n <= 10:
            discrete.append(c)
        else:
            continuous.append(c)
    return binary, discrete, continuous


def grid(n, ncols=3, w=4.6, h=3.4):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes


def main():
    config.ensure_dirs()
    if not config.TRAIN_CSV.exists():
        raise FileNotFoundError("Run step1_split_data.py first.")

    train = pd.read_csv(config.TRAIN_CSV)
    test = pd.read_csv(config.TEST_CSV)
    target = config.TARGET_COL
    id_col = detect_id_column(train)
    info = select_features(train, id_col, verbose=False)
    train = coerce_numeric(train, info["numeric"])
    classes = ordered_classes(train[target].astype(str).unique())
    # red = worst vision ... green = best vision (classes are ordered)
    palette = dict(zip(classes, sns.color_palette("RdYlGn", len(classes))))
    binary, discrete, continuous = split_feature_kinds(train, info["numeric"])
    lines = []

    # ---------------- text summary ----------------
    lines.append("=== EDA SUMMARY (training set) ===")
    lines.append(f"Rows: {len(train)}   Columns: {train.shape[1]}")
    lines.append(f"Patients: {train[id_col].nunique()}  (ID column: {id_col})")
    lines.append(f"Target: {target}  classes: {classes}")
    vc = train[target].value_counts()
    lines.append("\nClass counts:\n" + vc.to_string())
    lines.append(f"Imbalance ratio (largest/smallest): {vc.max() / vc.min():.2f}")
    lines.append(f"\nBinary features: {binary}")
    lines.append(f"Discrete numeric features: {discrete}")
    lines.append(f"Continuous features: {continuous}")
    lines.append(f"Categorical features: {info['categorical']}")
    lines.append("Dropped columns: " +
                 "; ".join(f"{k} ({v})" for k, v in info["dropped"].items()))
    miss = train.isna().mean().mul(100).round(2)
    lines.append("\nMissing values (%):\n" + miss[miss > 0].to_string()
                 if (miss > 0).any() else "\nMissing values: none")
    if continuous:
        lines.append("\nContinuous feature statistics:\n" +
                     train[continuous].describe().T.round(2).to_string())

    # ---------------- 01 class distribution ----------------
    fig, ax = plt.subplots(figsize=(6, 4))
    order = vc.index.tolist()
    sns.countplot(data=train, x=target, order=order, hue=target,
                  palette=palette, legend=False, ax=ax)
    for p, cnt in zip(ax.patches, vc.values):
        ax.annotate(f"{cnt}\n({cnt / len(train):.1%})",
                    (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
    ax.set_title("Class distribution of grouped_VA (train)")
    ax.set_ylabel("Number of records")
    ax.margins(y=0.18)
    save(fig, "01_class_distribution.png")

    # ---------------- 02 missing values ----------------
    fig, ax = plt.subplots(figsize=(7, max(3, 0.3 * train.shape[1])))
    miss_sorted = miss.sort_values()
    ax.barh(miss_sorted.index, miss_sorted.values, color="#4C72B0")
    ax.set_xlabel("Missing values (%)")
    ax.set_title("Missing values per column (train)")
    for i, v in enumerate(miss_sorted.values):
        if v > 0:
            ax.text(v, i, f" {v:.1f}%", va="center", fontsize=8)
    save(fig, "02_missing_values.png")

    # ---------------- 03 records per patient ----------------
    per_patient = train.groupby(id_col).size()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(per_patient, bins=min(30, per_patient.nunique()), color="#55A868",
            edgecolor="white")
    ax.set_xlabel("Records per patient")
    ax.set_ylabel("Number of patients")
    ax.set_title(f"Records per patient (mean = {per_patient.mean():.1f})")
    save(fig, "03_records_per_patient.png")
    lines.append(f"\nRecords per patient: mean {per_patient.mean():.2f}, "
                 f"min {per_patient.min()}, max {per_patient.max()}")

    # ---------------- 04 / 05 continuous features ----------------
    # Skewed voxel counts are plotted as log(1 + x), exactly as the model sees
    # them; otherwise almost all values would be squeezed into one bar.
    log_cols = set(info["log"])
    plot_df = train.copy()
    for c in continuous:
        if c in log_cols:
            plot_df[c] = np.log1p(plot_df[c])
    title_of = {c: (f"log(1 + {c})" if c in log_cols else c) for c in continuous}

    if continuous:
        fig, axes = grid(len(continuous))
        for ax, c in zip(axes, continuous):
            sns.histplot(data=plot_df, x=c, hue=target, hue_order=classes,
                         palette=palette, kde=True, element="step", bins=40,
                         stat="density", common_norm=False, ax=ax)
            ax.set_title(title_of[c])
            ax.set_xlabel("")
        fig.suptitle("Continuous features by grouped_VA", y=1.01)
        save(fig, "04_continuous_hist_by_class.png")

        fig, axes = grid(len(continuous))
        for ax, c in zip(axes, continuous):
            sns.boxplot(data=plot_df, x=target, y=c, order=classes, hue=target,
                        palette=palette, legend=False, ax=ax, fliersize=1)
            ax.set_title(title_of[c])
            ax.set_xlabel("")
            ax.set_ylabel("")
        fig.suptitle("Continuous features: boxplots by grouped_VA", y=1.01)
        save(fig, "05_continuous_box_by_class.png")

        # median of each feature per class (easy to read in the viva)
        med = train.groupby(target)[continuous].median().loc[classes]
        lines.append("\nMedian of continuous features per class:\n" +
                     med.round(1).T.to_string())

    # ---------------- 10 effect of the log transform ----------------
    show_log = [c for c in continuous if c in log_cols][:3]
    if show_log:
        fig, axes = plt.subplots(2, len(show_log),
                                 figsize=(4.6 * len(show_log), 6.5))
        axes = np.array(axes).reshape(2, -1)
        for j, c in enumerate(show_log):
            s = train[c].dropna()
            axes[0, j].hist(s, bins=60, color="#C44E52")
            axes[0, j].set_title(f"{c} (raw), skew = {s.skew():.1f}")
            axes[1, j].hist(np.log1p(s), bins=60, color="#4C72B0")
            axes[1, j].set_title(f"log(1 + {c}), skew = {np.log1p(s).skew():.1f}")
        fig.suptitle("Why we log-transform the OCT voxel counts", y=1.01)
        save(fig, "10_log_transform_effect.png")
        sk = train[list(log_cols)].skew().sort_values(ascending=False)
        lines.append("\nSkewness of log-transformed features (before):\n" +
                     sk.round(2).to_string())

    # ---------------- 06 binary biomarkers ----------------
    if binary:
        prev = (train.groupby(target)[binary].mean() * 100).loc[classes]
        fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(binary)), 4.5))
        prev.T.plot(kind="bar", ax=ax, color=[palette[c] for c in classes],
                    width=0.8)
        ax.set_ylabel("% of records where feature = 1")
        ax.set_title("Binary features (biomarkers): prevalence per class")
        ax.legend(title=target)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        save(fig, "06_binary_features_by_class.png")
        lines.append("\nBinary feature prevalence per class (%):\n" +
                     prev.round(1).to_string())

    # ---------------- 07 categorical + discrete ----------------
    cat_like = info["categorical"] + discrete
    if cat_like:
        fig, axes = grid(len(cat_like))
        for ax, c in zip(axes, cat_like):
            ct = pd.crosstab(train[c], train[target],
                             normalize="index")[classes] * 100
            ct = ct.sort_index()            # numeric order for numbers (0, 4, 8 ...)
            ct.index = ct.index.map(str)
            ct.plot(kind="bar", stacked=True, ax=ax,
                    color=[palette[k] for k in classes], legend=False)
            ax.set_title(c)
            ax.set_ylabel("% of records")
            ax.set_xlabel("")
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.suptitle("Categorical features: class share per category", y=1.01)
        fig.legend(handles, labels, title=target, loc="center left",
                   bbox_to_anchor=(1.0, 0.5))
        save(fig, "07_categorical_by_class.png")

    # ---------------- 08 correlation heatmap ----------------
    num = info["numeric"]
    if len(num) >= 2:
        corr = train[num].corr()
        size = max(6, 0.55 * len(num))
        fig, ax = plt.subplots(figsize=(size, size * 0.85))
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(corr, mask=mask, cmap="coolwarm", vmin=-1, vmax=1,
                    annot=len(num) <= 15, fmt=".2f", square=True,
                    cbar_kws={"shrink": 0.7}, ax=ax)
        ax.set_title("Correlation between numeric features (train)")
        save(fig, "08_correlation_heatmap.png")
        pairs = (corr.where(~np.tril(np.ones_like(corr, dtype=bool)))
                 .stack().abs().sort_values(ascending=False))
        lines.append("\nTop correlated feature pairs (|r|):\n" +
                     pairs.head(5).round(3).to_string())

    # ---------------- 09 train vs test distribution ----------------
    dist = pd.DataFrame({
        "Train": train[target].astype(str).value_counts(normalize=True),
        "Test": test[target].astype(str).value_counts(normalize=True),
    }).loc[classes] * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    dist.plot(kind="bar", ax=ax, color=["#4C72B0", "#DD8452"])
    ax.set_ylabel("% of records")
    ax.set_title("Class distribution: train vs test (patient-wise split)")
    plt.setp(ax.get_xticklabels(), rotation=0)
    save(fig, "09_train_vs_test_distribution.png")

    out = config.RESULTS_DIR / "eda_summary.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[eda] summary saved to {out.relative_to(config.ROOT_DIR)}")


if __name__ == "__main__":
    main()