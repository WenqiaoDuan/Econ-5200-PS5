"""Churn model pipeline (ECON 5200 PS5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any
from sklearn import metrics
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.linear_model import LogisticRegression


def build_pipeline(*args: Any, **kwargs: Any) -> Pipeline:
    """Return a pipeline with preprocessing fitted inside the CV folds."""

    num = ["tenure", "monthly_spend", "complaints", "inactive_days"]
    cat = ["segment"]

    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"),
                              StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore",
                              sparse_output=False), cat)
    ])

    kwargs.setdefault("C", 1)
    kwargs.setdefault("max_iter", 1000)

    return Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(*args, **kwargs))
    ])


def calibration_error(y_true: np.ndarray, y_prob: np.ndarray,
                      n_bins: int = 10) -> float:
    """Return the expected calibration error."""

    bins = np.minimum(
        np.floor(y_prob * n_bins).astype(int), n_bins - 1
    )

    error = 0.0

    for b in range(n_bins):
        mask = bins == b
        if np.sum(mask) > 0:
            gap = abs(y_true[mask].mean() - y_prob[mask].mean())
            error += gap * mask.mean()

    return float(error)


def evaluate(model: Pipeline, X: pd.DataFrame, y: np.ndarray) -> dict:
    """Return the metric set, including calibration."""

    y = np.asarray(y)
    p = model.predict_proba(X)[:, 1]

    fpr, tpr, _ = metrics.roc_curve(y, p)
    cost = 10 * y.mean() * (1 - tpr) + (1 - y.mean()) * fpr

    return {
        "Accuracy": metrics.accuracy_score(y, p >= 0.5),
        "ROC AUC": metrics.roc_auc_score(y, p),
        "AP": metrics.average_precision_score(y, p),
        "Min cost": cost.min(),
        "Brier score": metrics.brier_score_loss(y, p),
        "ECE": calibration_error(y, p),
        "Mean predicted": p.mean(),
        "Observed rate": y.mean()
    }


def targeting_value(model: Pipeline, X: pd.DataFrame, y: np.ndarray,
                    cost: float, depth: float, save_rate: float) -> float:
    """Return expected net revenue using the assumed save rate and discount cost."""

    assert 0 < depth <= 1
    assert 0 <= save_rate <= 1
    assert cost >= 0

    p = model.predict_proba(X)[:, 1]

    k = round(depth * len(X))
    top = np.argsort(-p, kind="stable")[:k]
    gain = 600 * save_rate * np.asarray(y)

    return float(gain[top].sum() - cost * k)


def check_prep_fitted_on(model: Pipeline,
                         X_train: pd.DataFrame) -> None:
    """Check that preprocessing gives the same result as fitting on X_train."""

    clean_prep = clone(model[:-1]).fit(X_train)

    expected = clean_prep.transform(X_train)
    actual = model[:-1].transform(X_train)

    assert expected.shape == actual.shape and np.allclose(expected, actual), \
        "Preprocessing learned from rows outside X_train"


if __name__ == "__main__":

    X = pd.DataFrame({
        "tenure": [5, 10, 15, 20, 25, 30, 55, 60],
        "monthly_spend": [30, 40, 50, 60, 70, 80, 140, 150],
        "complaints": [0, 1, 0, 2, 1, 2, 3, 4],
        "inactive_days": [5, 10, 15, 20, 25, 30, 50, 60],
        "segment": ["A", "B", "C", "A", "B", "C", "A", "B"]
    })

    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])

    X_train, X_test = X.iloc[:6], X.iloc[6:]
    y_train, y_test = y[:6], y[6:]

    model = build_pipeline().fit(X_train, y_train)

    check_prep_fitted_on(model, X_train)

    print("Clean model passes")
    print(evaluate(model, X_test, y_test))
    print(targeting_value(model, X_test, y_test, 20, 0.5, 0.25))

    prep_all = clone(model["prep"]).fit(X)

    leak_all = Pipeline([
        ("prep", prep_all),
        ("model", LogisticRegression(C=1, max_iter=1000).fit(
            prep_all.transform(X_train), y_train))
    ])

    leak_scale = build_pipeline().fit(X_train, y_train)

    num = ["tenure", "monthly_spend", "complaints", "inactive_days"]

    num_steps = leak_scale["prep"].named_transformers_["num"]

    num_steps[1].fit(num_steps[0].transform(X[num]))

    all_model = build_pipeline().fit(X, y)

    for name, m in [
        ("Leak 1", leak_all),
        ("Leak 2", leak_scale),
        ("All rows", all_model)
    ]:
        try:
            check_prep_fitted_on(m, X_train)
        except AssertionError:
            print(name, ": Leakage detected")
        else:
            raise AssertionError(name + ": Leakage test failed")
