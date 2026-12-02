"""Gender is patient METADATA: it must never reach training, prediction or SHAP.

Covers: metadata separation, exclusion from training/transformed features, Male/Female
prediction and SHAP invariance, global SHAP, saved-model loading and consistency,
SHAP reconstruction, and the archived (superseded) Gender-inclusive results.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import (
    CATEGORICAL_FEATURES, FEATURES, GENDER_OPTIONS, METADATA_FEATURES, NUMERIC_FEATURES,
    PROJECT_ROOT, RANDOM_STATE, RAW_INPUT_COLUMNS, TARGET, load_cleveland, make_split,
    validate_model_input,
)
from src.evaluation import compute_metrics
from src.explain import build_explainer, contribution_table, explain_patient, global_importance
from src.patient import PatientRecord, build_patient_record, predict_for_record
from src.pipeline import build_logistic_regression_pipeline, build_random_forest_pipeline

MODEL_PATH = PROJECT_ROOT / "models" / "heart_model_logreg.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
ARCHIVED_METRICS = PROJECT_ROOT / "models" / "archive" / "metrics_gender_inclusive_SUPERSEDED.json"
FORBIDDEN = ("sex", "gender")
TOL = 1e-12


def contains_forbidden(text) -> bool:
    return any(tok in str(text).lower() for tok in FORBIDDEN)


@pytest.fixture(scope="module")
def fitted():
    df = load_cleveland()
    X_train, X_test, y_train, y_test = make_split(df)
    model = build_logistic_regression_pipeline()
    model.fit(X_train, y_train)
    explainer, names = build_explainer(model, X_train)
    return {"df": df, "model": model, "explainer": explainer, "names": names,
            "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}


def records_for(row: pd.Series):
    """Same clinical measurements, two patients: one Male, one Female."""
    clinical = {k: float(row[k]) for k in FEATURES}
    return (build_patient_record("Male", clinical), build_patient_record("Female", clinical))


# ---------------------------------------------------------------- metadata separation
def test_gender_is_a_metadata_feature_not_a_predictive_one():
    assert METADATA_FEATURES == ["sex"]
    assert "sex" not in FEATURES
    assert len(FEATURES) == 12 and len(RAW_INPUT_COLUMNS) == 13
    assert set(RAW_INPUT_COLUMNS) - set(FEATURES) == {"sex"}
    assert GENDER_OPTIONS == ("Male", "Female")


def test_record_keeps_gender_in_metadata_and_only_clinical_in_clinical(fitted):
    row = fitted["X_test"].iloc[0]
    male, female = records_for(row)
    assert isinstance(male, PatientRecord)
    assert male.metadata == {"gender": "Male"}
    assert female.metadata == {"gender": "Female"}
    for rec in (male, female):
        assert list(rec.clinical.columns) == list(FEATURES)
        assert not any(contains_forbidden(c) for c in rec.clinical.columns)
        assert len(rec.clinical) == 1


def test_record_rejects_invalid_gender_and_leaked_or_missing_fields(fitted):
    clinical = {k: float(fitted["X_test"].iloc[0][k]) for k in FEATURES}
    with pytest.raises(ValueError):
        build_patient_record("Other", clinical)
    with pytest.raises(ValueError):
        build_patient_record("Male", {**clinical, "sex": 1})
    with pytest.raises(ValueError):
        build_patient_record("Male", {**clinical, "gender": "Male"})
    with pytest.raises(ValueError):
        build_patient_record("Male", {k: v for k, v in clinical.items() if k != "age"})


def test_model_input_guard_rejects_gender_columns(fitted):
    clean = fitted["X_test"].iloc[[0]]
    assert list(validate_model_input(clean).columns) == list(FEATURES)
    with pytest.raises(ValueError):
        validate_model_input(clean.assign(sex=1.0))
    with pytest.raises(ValueError):
        validate_model_input(clean.assign(Gender="Male"))
    with pytest.raises(ValueError):
        explain_patient(fitted["model"], fitted["explainer"], fitted["names"], clean.assign(sex=1.0))


# ---------------------------------------------------------------- training / transformed features
def test_dataset_keeps_sex_column_but_split_features_exclude_it(fitted):
    assert "sex" in fitted["df"].columns          # dataset handling unchanged
    for X in (fitted["X_train"], fitted["X_test"]):
        assert "sex" not in X.columns
        assert list(X.columns) == list(FEATURES)


def test_split_rows_identical_to_previous_gender_inclusive_split(fitted):
    df = fitted["df"]
    old_X = df[RAW_INPUT_COLUMNS]
    _, old_test, _, _ = train_test_split(old_X, df[TARGET], test_size=0.2,
                                         stratify=df[TARGET], random_state=RANDOM_STATE)
    assert fitted["X_test"].index.tolist() == old_test.index.tolist()


def test_fitted_models_never_saw_gender(fitted):
    lr = fitted["model"]
    assert list(lr.feature_names_in_) == list(FEATURES)
    assert list(lr.named_steps["preprocess"].feature_names_in_) == list(FEATURES)
    assert lr.named_steps["model"].n_features_in_ == len(lr.named_steps["preprocess"].get_feature_names_out())
    rf = build_random_forest_pipeline().fit(fitted["X_train"], fitted["y_train"])
    assert list(rf.feature_names_in_) == list(FEATURES)  # comparison model is Gender-free too


def test_transformed_features_contain_no_gender(fitted):
    prep = fitted["model"].named_steps["preprocess"]
    names = list(fitted["names"])
    assert not any(contains_forbidden(n) for n in names)
    onehot = prep.named_transformers_["cat"].named_steps["onehot"]
    assert len(names) == len(NUMERIC_FEATURES) + sum(len(c) for c in onehot.categories_)  # 8 + 13 = 21
    assert {n for n in names if n.startswith("num__")} == {f"num__{f}" for f in NUMERIC_FEATURES}
    for n in names:
        if n.startswith("cat__"):
            assert any(n.split("__", 1)[1].startswith(f"{f}_") for f in CATEGORICAL_FEATURES)


def test_extra_columns_cannot_influence_the_fitted_pipeline(fitted):
    """Even if a stray column were present at the sklearn level, the preprocessor drops it."""
    clean = fitted["X_test"].iloc[[0]]
    with_extra = clean.assign(sex=0.0)
    prep = fitted["model"].named_steps["preprocess"]
    assert np.array_equal(prep.transform(clean), prep.transform(with_extra.assign(sex=1.0)))


def test_control_a_model_that_includes_sex_would_react_to_it(fitted):
    """Negative control: proves the invariance tests below can actually detect leakage."""
    df = fitted["df"]
    X_all = df.loc[fitted["X_train"].index, list(FEATURES) + ["sex"]]
    pre = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]),
         NUMERIC_FEATURES + ["sex"]),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         CATEGORICAL_FEATURES),
    ])
    leaky = Pipeline([("preprocess", pre), ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))])
    leaky.fit(X_all, fitted["y_train"])
    row = df.loc[[fitted["X_test"].index[0]], list(FEATURES) + ["sex"]]
    p_m = leaky.predict_proba(row.assign(sex=1.0))[0, 1]
    p_f = leaky.predict_proba(row.assign(sex=0.0))[0, 1]
    assert abs(p_m - p_f) > 1e-3


# ---------------------------------------------------------------- Male / Female invariance
def test_male_and_female_have_identical_probability_and_class(fitted):
    for i in range(len(fitted["X_test"])):          # every test patient
        male, female = records_for(fitted["X_test"].iloc[i])
        a = predict_for_record(fitted["model"], fitted["explainer"], fitted["names"], male)
        b = predict_for_record(fitted["model"], fitted["explainer"], fitted["names"], female)
        assert a["probability_class1"] == b["probability_class1"]            # bit-for-bit
        assert a["probability_class1"] == pytest.approx(b["probability_class1"], abs=TOL)
        assert a["predicted_class"] == b["predicted_class"]
        assert a["log_odds"] == pytest.approx(b["log_odds"], abs=TOL)


def test_male_and_female_have_identical_local_shap(fitted):
    for i in range(len(fitted["X_test"])):
        male, female = records_for(fitted["X_test"].iloc[i])
        a = predict_for_record(fitted["model"], fitted["explainer"], fitted["names"], male)
        b = predict_for_record(fitted["model"], fitted["explainer"], fitted["names"], female)
        assert set(a["contributions"]) == set(b["contributions"]) == set(FEATURES)
        for feat in FEATURES:
            assert a["contributions"][feat] == pytest.approx(b["contributions"][feat], abs=TOL)
        assert a["base_value"] == pytest.approx(b["base_value"], abs=TOL)


def test_shap_output_contains_no_gender_or_sex(fitted):
    male, _ = records_for(fitted["X_test"].iloc[0])
    result = predict_for_record(fitted["model"], fitted["explainer"], fitted["names"], male)
    assert not any(contains_forbidden(k) for k in result["contributions"])
    assert not any(contains_forbidden(k) for k in result)
    table = contribution_table(result, male.clinical.iloc[0])
    assert not any(contains_forbidden(v) for v in table["Feature"])
    assert list(table.columns) and not any(contains_forbidden(c) for c in table.columns)
    assert set(table["Feature"]) == set(FEATURES)


def test_changing_clinical_measurements_still_changes_the_prediction(fitted):
    base = {k: float(fitted["X_test"].iloc[0][k]) for k in FEATURES}
    low = dict(base, ca=0.0, thal=3.0, cp=3.0, exang=0.0, oldpeak=0.0)
    high = dict(base, ca=3.0, thal=7.0, cp=4.0, exang=1.0, oldpeak=3.5)
    r_low = predict_for_record(fitted["model"], fitted["explainer"], fitted["names"], build_patient_record("Male", low))
    r_high = predict_for_record(fitted["model"], fitted["explainer"], fitted["names"], build_patient_record("Male", high))
    assert r_high["probability_class1"] > r_low["probability_class1"] + 0.2
    assert r_low["predicted_class"] == 0 and r_high["predicted_class"] == 1
    assert r_high["contributions"]["ca"] > r_low["contributions"]["ca"]
    # ... and a single clinical change moves the probability even when Gender is held fixed
    for gender in GENDER_OPTIONS:
        a = predict_for_record(fitted["model"], fitted["explainer"], fitted["names"], build_patient_record(gender, base))
        b = predict_for_record(fitted["model"], fitted["explainer"], fitted["names"],
                               build_patient_record(gender, dict(base, ca=(base["ca"] + 2) % 4)))
        assert a["probability_class1"] != b["probability_class1"]


# ---------------------------------------------------------------- SHAP
def test_shap_reconstructs_model_output_for_both_genders(fitted):
    for i in range(len(fitted["X_test"])):
        for rec in records_for(fitted["X_test"].iloc[i]):
            r = predict_for_record(fitted["model"], fitted["explainer"], fitted["names"], rec)
            assert r["base_value"] + sum(r["contributions"].values()) == pytest.approx(r["log_odds"], abs=1e-6)
            assert 1 / (1 + np.exp(-r["log_odds"])) == pytest.approx(r["probability_class1"], abs=1e-9)


def test_global_shap_excludes_gender(fitted):
    imp = global_importance(fitted["model"], fitted["explainer"], fitted["names"], fitted["X_test"])
    assert set(imp.index) == set(FEATURES) and len(imp) == 12
    assert not any(contains_forbidden(i) for i in imp.index)
    with pytest.raises(ValueError):   # global SHAP also refuses a frame that carries Gender
        global_importance(fitted["model"], fitted["explainer"], fitted["names"],
                          fitted["X_test"].assign(sex=1.0))


# ---------------------------------------------------------------- saved artifacts
def test_saved_model_loads_and_is_gender_free():
    assert MODEL_PATH.exists(), "run `python train_model.py` first"
    bundle = joblib.load(MODEL_PATH)
    assert list(bundle["features"]) == list(FEATURES)
    assert bundle["metadata_excluded"] == ["sex"]
    pipe = bundle["pipeline"]
    assert list(pipe.feature_names_in_) == list(FEATURES)
    assert not any(contains_forbidden(n) for n in pipe.named_steps["preprocess"].get_feature_names_out())


def test_saved_model_predictions_match_a_fresh_fit_and_the_reported_metrics(fitted):
    pipe = joblib.load(MODEL_PATH)["pipeline"]
    saved_p = pipe.predict_proba(fitted["X_test"])[:, 1]
    fresh_p = fitted["model"].predict_proba(fitted["X_test"])[:, 1]
    assert np.allclose(saved_p, fresh_p, atol=1e-8)                 # prediction consistency
    reported = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["logistic_regression_test"]
    actual = compute_metrics(fitted["y_test"], saved_p)
    for key in ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc"]:
        assert actual[key] == pytest.approx(reported[key], abs=1e-9)
    assert actual["confusion_matrix"] == reported["confusion_matrix"]


def test_saved_model_male_female_invariance_and_shap(fitted):
    pipe = joblib.load(MODEL_PATH)["pipeline"]
    explainer, names = build_explainer(pipe, fitted["X_train"])
    for i in range(10):
        male, female = records_for(fitted["X_test"].iloc[i])
        a = predict_for_record(pipe, explainer, names, male)
        b = predict_for_record(pipe, explainer, names, female)
        assert a["probability_class1"] == b["probability_class1"]
        assert a["contributions"] == b["contributions"]
        assert a["base_value"] + sum(a["contributions"].values()) == pytest.approx(a["log_odds"], abs=1e-6)


def test_metrics_json_documents_gender_exclusion():
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert m["status"].startswith("CURRENT")
    assert m["gender_policy"]["gender_in_model_features"] is False
    assert m["gender_policy"]["model_features"] == list(FEATURES)
    assert m["dataset"]["features"] == 12
    assert "sex" not in m["dataset"]["missing_values_per_column"]
    assert set(m["global_shap_importance"]) == set(FEATURES)
    assert not any(contains_forbidden(k) for k in m["global_shap_importance"])
    assert m["split"]["random_state"] == RANDOM_STATE
    assert (PROJECT_ROOT / "results" / "shap_global_importance.png").exists()


def test_training_script_guard_detects_gender_leakage(fitted):
    from train_model import assert_gender_excluded
    assert_gender_excluded(fitted["X_train"], fitted["model"], fitted["names"])  # passes when clean
    with pytest.raises(AssertionError):
        assert_gender_excluded(fitted["X_train"].assign(sex=1.0), fitted["model"], fitted["names"])
    with pytest.raises(AssertionError):
        assert_gender_excluded(fitted["X_train"], fitted["model"], list(fitted["names"]) + ["num__sex"])


def test_old_gender_inclusive_results_are_archived_and_labelled_superseded():
    old = json.loads(ARCHIVED_METRICS.read_text(encoding="utf-8"))
    assert "SUPERSEDED" in old["status"] and "do not" in old["status"].lower()
    assert "sex" in old["global_shap_importance"]       # it really is the old Gender-inclusive result
    archive = PROJECT_ROOT / "results" / "archive"
    assert len(list(archive.glob("*_gender_inclusive_SUPERSEDED.png"))) == 3
    current = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert current["logistic_regression_test"] != old["logistic_regression_test"]  # not carried over
