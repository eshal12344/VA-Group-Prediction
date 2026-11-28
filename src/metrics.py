"""
src/metrics.py  -  Evaluation metrics used everywhere.
Owner: BILAL

Why these metrics?
  * Accuracy          - % correct. Misleading when classes are imbalanced.
  * Balanced accuracy - mean recall of each class; fair under imbalance.
  * Precision (macro) - of the records predicted as class k, how many are k.
  * Recall (macro)    - of the real class-k records, how many we found.
  * F1 (macro)        - harmonic mean of precision & recall, averaged over
                        classes with EQUAL weight -> our main metric, because
                        every VA group (incl. the rare "poor vision" one)
                        matters clinically.
  * F1 (weighted)     - F1 averaged by class size.
  * Cohen's kappa     - agreement beyond chance.
  * ROC-AUC (macro, one-vs-rest) - how well the predicted probabilities rank
                        the classes, independent of a threshold.
  * Within-one-group accuracy - VA groups are ORDERED (0-35 < 36-52 < 53-69
                        < ge70). A prediction that is off by one neighbouring
                        group is a much smaller error than one off by three.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import label_binarize

import config


def ordered_classes(labels):
    """Return the class labels in clinical order (worst -> best vision)."""
    labels = [str(c) for c in labels]
    if set(labels) <= set(config.CLASS_ORDER):
        return [c for c in config.CLASS_ORDER if c in labels]
    return sorted(labels)


def within_one_accuracy(y_true, y_pred):
    """% of predictions that are the correct group or a neighbouring group."""
    order = {c: i for i, c in enumerate(config.CLASS_ORDER)}
    try:
        t = np.array([order[str(v)] for v in y_true])
        p = np.array([order[str(v)] for v in y_pred])
    except KeyError:
        return np.nan
    return float(np.mean(np.abs(t - p) <= 1))


# built-in scikit-learn scorer names used by GridSearchCV / learning_curve
CV_SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
    "f1_weighted": "f1_weighted",
}


def compute_metrics(y_true, y_pred, y_proba=None, classes=None):
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "within_one_group_acc": within_one_accuracy(y_true, y_pred),
    }
    if y_proba is not None and classes is not None:
        try:
            if len(classes) == 2:
                m["roc_auc_ovr_macro"] = roc_auc_score(
                    (np.asarray(y_true) == classes[1]).astype(int), y_proba[:, 1])
            else:
                y_bin = label_binarize(y_true, classes=classes)
                m["roc_auc_ovr_macro"] = roc_auc_score(
                    y_bin, y_proba, average="macro", multi_class="ovr")
        except ValueError:
            m["roc_auc_ovr_macro"] = np.nan
    return m