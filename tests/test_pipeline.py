"""Tests for the model pipeline, metrics and SHAP explanations."""

import numpy as np
import pandas as pd
import pytest

from src.data import FEATURES, load_cleveland, make_split
from src.evaluation import compute_metrics
from src.explain import build_explainer, contribution_table, explain_patient, global_importance
from src.pipeline import build_logistic_regression_pipeline


@pytest.fixture(scope="module")
def fitted():
    df = load_cleveland()
    X_train, X_test, y_train, y_test = make_split(df)
    model = build_logistic_regression_pipeline()
    model.fit(X_train, y_train)
    explainer, names = build_explainer(model, X_train)
    return model, explainer, names, X_train, X_test, y_test


def test_probabilities_are_valid(fitted):
    model, _, _, _, X_test, _ = fitted
    proba = model.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert np.all(proba >= 0) and np.all(proba <= 1)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_shap_contributions_add_up_to_model_output(fitted):
    """base value + sum of contributions must equal the model's log-odds output."""
    model, explainer, names, _, X_test, _ = fitted
    for i in range(5):
        patient = X_test.iloc[[i]]
        result = explain_patient(model, explainer, names, patient)
        total = result["base_value"] + sum(result["contributions"].values())
        assert total == pytest.approx(result["log_odds"], abs=1e-6)


def test_explanation_covers_all_original_features(fitted):
    model, explainer, names, _, X_test, _ = fitted
    result = explain_patient(model, explainer, names, X_test.iloc[[0]])
    assert set(result["contributions"].keys()) == set(FEATURES)


def test_contribution_table_is_sorted_by_size(fitted):
    model, explainer, names, _, X_test, _ = fitted
    row = X_test.iloc[0]
    result = explain_patient(model, explainer, names, X_test.iloc[[0]])
    table = contribution_table(result, row)
    magnitudes = table["Contribution (log-odds)"].abs().tolist()
    assert magnitudes == sorted(magnitudes, reverse=True)
    assert len(table) == len(FEATURES)


def test_global_importance_has_one_entry_per_feature(fitted):
    model, explainer, names, _, X_test, _ = fitted
    imp = global_importance(model, explainer, names, X_test)
    assert len(imp) == len(FEATURES)
    assert (imp >= 0).all()


def test_metrics_on_a_known_example():
    y_true = [0, 0, 1, 1]
    y_prob = [0.1, 0.6, 0.4, 0.9]  # at threshold 0.5: preds 0,1,0,1
    m = compute_metrics(y_true, y_prob)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall_sensitivity"] == pytest.approx(0.5)
    assert m["specificity"] == pytest.approx(0.5)
    assert m["roc_auc"] == pytest.approx(0.75)


def test_model_is_reasonable_on_test_set(fitted):
    """Sanity check only (not a tuned target): model should beat random guessing clearly."""
    model, _, _, _, X_test, y_test = fitted
    m = compute_metrics(y_test, model.predict_proba(X_test)[:, 1])
    assert m["roc_auc"] > 0.8
    assert m["accuracy"] > 0.7
