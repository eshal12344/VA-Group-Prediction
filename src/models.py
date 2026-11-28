"""
src/models.py  -  The classifiers we compare and their hyper-parameter grids.
Owner: BILAL

Seven different families of classifiers + one baseline:
  0. Dummy (most frequent)  - baseline: any real model must beat this
  1. Logistic Regression    - linear model, simple & interpretable
  2. K-Nearest Neighbours   - distance based, no training phase
  3. Linear SVM             - maximum-margin linear boundary; probabilities
                              come from calibration (CalibratedClassifierCV)
  4. Decision Tree          - human-readable if/else rules
  5. Random Forest          - many trees on random subsets (bagging)
  6. Gradient Boosting      - trees built one after another, each fixing
                              the previous errors (boosting)
  7. MLP Neural Network     - small feed-forward neural network

Note on the SVM: the dataset has ~90,000 training rows. A kernel (RBF) SVM
scales roughly with n^2 - n^3 and would need hours, so a LINEAR SVM is used.

class_weight="balanced" gives rare classes a larger weight in the loss so
the model does not ignore them (the dataset is imbalanced).
Grid keys use the prefix "model__" because the classifier sits inside a
Pipeline step named "model".
"""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

import config

RS = config.RANDOM_STATE


def get_models(fast=False):
    """Return {name: (estimator, param_grid)}.
    fast=True uses smaller grids (for a quick check)."""
    models = {
        "Baseline (Most Frequent)": (
            DummyClassifier(strategy="most_frequent"), {}),

        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced",
                               random_state=RS),
            {"model__C": [0.1, 1, 10]}),

        "KNN": (
            KNeighborsClassifier(n_jobs=1),
            {"model__n_neighbors": [25, 75, 151],
             "model__weights": ["distance"]}),

        "Linear SVM": (
            CalibratedClassifierCV(
                LinearSVC(class_weight="balanced", dual=False,
                          max_iter=5000, random_state=RS),
                cv=3),
            {"model__estimator__C": [0.1, 1, 10]}),

        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RS),
            {"model__max_depth": [4, 6, 8, 12],
             "model__min_samples_leaf": [20, 50]}),

        "Random Forest": (
            RandomForestClassifier(n_estimators=150, max_samples=0.5,
                                   class_weight="balanced", n_jobs=1,
                                   random_state=RS),
            {"model__max_depth": [10, 14, 20],
             "model__min_samples_leaf": [10, 25]}),

        "Gradient Boosting": (
            HistGradientBoostingClassifier(class_weight="balanced",
                                           max_iter=400, early_stopping=True,
                                           random_state=RS),
            {"model__learning_rate": [0.05, 0.1],
             "model__max_leaf_nodes": [15, 31]}),

        "MLP Neural Network": (
            MLPClassifier(max_iter=200, early_stopping=True,
                          random_state=RS),
            {"model__hidden_layer_sizes": [(64,), (128, 64)],
             "model__alpha": [1e-4, 1e-3]}),
    }

    if fast:  # keep only the first value of every hyper-parameter list
        models = {n: (est, {k: v[:1] for k, v in grid.items()})
                  for n, (est, grid) in models.items()}
    return models