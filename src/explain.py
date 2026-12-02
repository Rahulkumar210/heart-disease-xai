"""SHAP explanations for the Logistic Regression pipeline.

For a linear model, SHAP values are exact and fast (shap.LinearExplainer).
Each SHAP value is a contribution in LOG-ODDS units:
  - positive value  -> pushes the prediction toward class 1 (heart disease label)
  - negative value  -> pushes the prediction toward class 0
  - base value + sum(all contributions) = the model's log-odds output for that patient.

One-hot columns (e.g. cp_1.0, cp_4.0) are summed back into their original
feature (cp), so the explanation shows one row per clinical measurement.

Gender is patient metadata and is NOT part of the model, so it cannot appear in any SHAP
output: every function here only accepts the approved predictive features
(see src.data.validate_model_input).
"""

import numpy as np
import pandas as pd
import shap

from src.data import CATEGORICAL_FEATURES, CODE_LABELS, FEATURES, validate_model_input


def build_explainer(pipeline, X_background: pd.DataFrame):
    """Create a SHAP LinearExplainer using the transformed training data as background."""
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    X_background = validate_model_input(X_background)
    background = preprocess.transform(X_background)
    explainer = shap.LinearExplainer(model, background)
    return explainer, preprocess.get_feature_names_out()


def original_feature_of(transformed_name: str) -> str:
    """Map 'num__age' -> 'age' and 'cat__cp_4.0' -> 'cp'."""
    name = transformed_name.split("__", 1)[1]
    for feat in CATEGORICAL_FEATURES:
        if name.startswith(f"{feat}_"):
            return feat
    return name


def aggregate_by_feature(transformed_names, shap_row) -> dict:
    """Sum transformed-column SHAP values back to the original predictive features."""
    totals = {feat: 0.0 for feat in FEATURES}
    for name, value in zip(transformed_names, shap_row):
        totals[original_feature_of(name)] += float(value)
    return totals


def explain_patient(pipeline, explainer, transformed_names, patient: pd.DataFrame) -> dict:
    """Return the prediction, probability and per-feature SHAP contributions for one patient."""
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    patient = validate_model_input(patient)  # rejects Gender/sex and any non-approved column
    x_t = preprocess.transform(patient)
    shap_values = explainer.shap_values(x_t)
    shap_row = np.asarray(shap_values)[0]

    contributions = aggregate_by_feature(transformed_names, shap_row)
    log_odds = float(model.decision_function(x_t)[0])
    probability = float(pipeline.predict_proba(patient)[0, 1])
    base_value = float(np.asarray(explainer.expected_value).ravel()[0])

    return {
        "probability_class1": probability,
        "predicted_class": int(probability >= 0.5),
        "log_odds": log_odds,
        "base_value": base_value,
        "contributions": contributions,
    }


def contribution_table(result: dict, patient_row: pd.Series) -> pd.DataFrame:
    """Readable table: feature, patient's value, and contribution (sorted by size)."""
    rows = []
    for feat, value in result["contributions"].items():
        raw = patient_row[feat]
        if feat in CODE_LABELS:
            shown = CODE_LABELS[feat].get(int(raw), str(raw))
        else:
            shown = f"{raw:g}"
        rows.append({
            "Feature": feat,
            "Patient value": shown,
            "Contribution (log-odds)": round(value, 4),
            "Direction": "Toward heart disease label" if value > 0 else "Toward no-disease label",
        })
    table = pd.DataFrame(rows)
    table["_abs"] = table["Contribution (log-odds)"].abs()
    return table.sort_values("_abs", ascending=False).drop(columns="_abs").reset_index(drop=True)


def global_importance(pipeline, explainer, transformed_names, X: pd.DataFrame) -> pd.Series:
    """Mean absolute SHAP value per original feature across many patients."""
    preprocess = pipeline.named_steps["preprocess"]
    X = validate_model_input(X)
    shap_values = np.asarray(explainer.shap_values(preprocess.transform(X)))
    per_feature = {feat: [] for feat in FEATURES}
    for row in shap_values:
        totals = aggregate_by_feature(transformed_names, row)
        for feat, value in totals.items():
            per_feature[feat].append(value)
    importance = {feat: float(np.mean(np.abs(vals))) for feat, vals in per_feature.items()}
    return pd.Series(importance).sort_values(ascending=False)
