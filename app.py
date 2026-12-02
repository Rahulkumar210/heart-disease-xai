"""Streamlit website: Explainable AI heart disease risk prototype.

Run from the project folder:
    streamlit run app.py

ACADEMIC PROTOTYPE ONLY. The output is NOT a medical diagnosis.
"""

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data import (
    CODE_LABELS, FEATURES, GENDER_OPTIONS, PROJECT_ROOT, dataset_summary, load_cleveland, make_split,
)
from src.explain import build_explainer, contribution_table
from src.patient import build_patient_record, predict_for_record

MODEL_PATH = PROJECT_ROOT / "models" / "heart_model_logreg.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
RESULTS_DIR = PROJECT_ROOT / "results"

GENDER_NOTE = (
    "Gender is collected as patient metadata for record completeness, but it is intentionally "
    "excluded from the predictive model and SHAP explanations. Therefore, changing Gender alone "
    "does not affect the predicted probability or explanation."
)

DISCLAIMER = (
    "**Academic prototype only.** This tool is not a medical diagnosis, does not give a "
    "guaranteed future risk, and must not be used for treatment decisions. "
    "Consult a qualified clinician."
)


@st.cache_resource(show_spinner="Loading trained model...")
def load_model_and_explainer():
    """Load the saved pipeline and build the SHAP explainer once per session."""
    if not MODEL_PATH.exists():
        return None
    try:
        bundle = joblib.load(MODEL_PATH)
    except Exception:  # e.g. file saved by a different scikit-learn version
        return None
    pipeline = bundle["pipeline"]
    # Safety: refuse any model that was not trained on exactly the approved (Gender-free) features.
    if list(bundle.get("features", [])) != list(FEATURES) or \
            list(pipeline.named_steps["preprocess"].feature_names_in_) != list(FEATURES):
        return None
    X_train, _, _, _ = make_split(load_cleveland())
    explainer, transformed_names = build_explainer(pipeline, X_train)
    return pipeline, explainer, transformed_names


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


def show_missing_model_message():
    st.error(
        "A compatible trained (Gender-excluded) model was not found. Run the training step first:\n\n"
        "`python train_model.py`\n\nThen restart the app."
    )


def page_home():
    st.title("Explainable AI-Based Clinical Decision Support System")
    st.subheader("Heart disease risk prediction with feature-level explanations")
    st.markdown(
        """
This prototype estimates whether a patient's **angiographic heart disease label** matches
the pattern learned from the UCI Cleveland dataset, and shows **which clinical measurements
pushed that estimate up or down**.

**What is Explainable AI (XAI)?** Many machine learning models give an answer with no reason.
Explainable AI methods show the reasons. Here, a Logistic Regression model is explained with
**SHAP** (SHapley Additive exPlanations), which assigns each input a contribution to the
prediction.

**How to use it**
1. Open **Patient Input** and enter the clinical measurements (Gender is recorded as metadata only).
2. Click **Predict** to see the model's output.
3. Open **Explain This Prediction** to see the contributions.
4. Open **Model Performance** to see how the model did on held-out test data.
        """
    )
    st.info(GENDER_NOTE)
    st.warning(DISCLAIMER)


def page_patient_input():
    st.title("Patient Input")
    st.caption("Enter the patient's Gender (metadata only) and the 12 clinical measurements used by the model. "
               "Limits follow the dataset's typical ranges.")
    st.info(GENDER_NOTE)
    st.warning(DISCLAIMER)

    with st.form("patient_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age (years)", min_value=20, max_value=100, value=55, step=1)
            gender = st.selectbox(
                "Gender", list(GENDER_OPTIONS), key="gender",
                help="Stored as patient metadata only. It is not used by the model or by SHAP.",
            )
            cp = st.selectbox("Chest pain type", [1, 2, 3, 4], format_func=lambda v: CODE_LABELS["cp"][v])
            trestbps = st.number_input("Resting blood pressure (mm Hg)", min_value=80, max_value=220, value=130, step=1)
        with c2:
            chol = st.number_input("Serum cholesterol (mg/dl)", min_value=100, max_value=600, value=240, step=1)
            fbs = st.selectbox("Fasting blood sugar above 120 mg/dl", [0, 1], format_func=lambda v: CODE_LABELS["fbs"][v])
            restecg = st.selectbox("Resting ECG result", [0, 1, 2], format_func=lambda v: CODE_LABELS["restecg"][v])
            thalach = st.number_input("Maximum heart rate achieved (bpm)", min_value=60, max_value=230, value=150, step=1)
        with c3:
            exang = st.selectbox("Exercise-induced angina", [0, 1], format_func=lambda v: CODE_LABELS["exang"][v])
            oldpeak = st.number_input("ST depression induced by exercise (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
            slope = st.selectbox("Slope of peak exercise ST segment", [1, 2, 3], format_func=lambda v: CODE_LABELS["slope"][v])
            ca = st.selectbox("Major vessels coloured by fluoroscopy (0-3)", [0, 1, 2, 3])
            thal = st.selectbox("Thalassemia test result", [3, 6, 7], format_func=lambda v: CODE_LABELS["thal"][v])
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        loaded = load_model_and_explainer()
        if loaded is None:
            show_missing_model_message()
            return
        pipeline, explainer, names = loaded

        # Strict separation: Gender goes to metadata; only the clinical features reach the model.
        record = build_patient_record(
            gender=gender,
            clinical_values={
                "age": age, "cp": cp, "trestbps": trestbps, "chol": chol,
                "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
                "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
            },
        )
        result = predict_for_record(pipeline, explainer, names, record)
        st.session_state["patient_metadata"] = record.metadata
        st.session_state["patient_row"] = record.clinical.iloc[0]
        st.session_state["result"] = result
        st.session_state["patient_df"] = record.clinical

    if "result" in st.session_state:
        result = st.session_state["result"]
        prob = result["probability_class1"]
        st.subheader("Prediction")
        meta = st.session_state.get("patient_metadata", {})
        if meta:
            st.caption(f"Patient metadata (not used by the model): Gender = {meta.get('gender', 'n/a')}")
        m1, m2 = st.columns(2)
        m1.metric("Estimated probability of the disease label", f"{prob:.1%}")
        label = "Class 1 (disease label)" if result["predicted_class"] == 1 else "Class 0 (no disease label)"
        m2.metric("Model classification (threshold 0.50)", label)
        st.info("Neutral output: this is the model's classification for this input only, not a diagnosis. "
                "Open **Explain This Prediction** to see which inputs drove it.")
        st.warning(DISCLAIMER)


def page_explain():
    st.title("Explain This Prediction")
    if "result" not in st.session_state:
        st.info("No prediction yet. Enter values on the **Patient Input** page and click **Predict**.")
        return

    result = st.session_state["result"]
    patient_row = st.session_state["patient_row"]
    table = contribution_table(result, patient_row)

    st.markdown(
        "Each row shows one clinical measurement and how much it **moved the model's score**. "
        "Red bars push toward the disease label; blue bars push toward the no-disease label. "
        "Values are SHAP contributions in log-odds units. Gender is not a model input, so it does not "
        "appear here."
    )

    top = table.iloc[0]
    direction = "toward the disease label" if top["Contribution (log-odds)"] > 0 else "toward the no-disease label"
    st.success(f"The largest influence is **{top['Feature']}** (patient value: {top['Patient value']}), "
               f"pushing the score {direction}.")

    fig, ax = plt.subplots(figsize=(7, 5))
    plot_df = table.iloc[::-1]
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in plot_df["Contribution (log-odds)"]]
    ax.barh(plot_df["Feature"], plot_df["Contribution (log-odds)"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP contribution (log-odds)")
    ax.set_title("Feature contributions for this patient")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(table, use_container_width=True, hide_index=True)

    with st.expander("Consistency check"):
        total = result["base_value"] + table["Contribution (log-odds)"].sum()
        st.write(
            f"Base value (average model output) = {result['base_value']:.4f}. "
            f"Base value + sum of contributions = {total:.4f}. "
            f"Model's direct log-odds output = {result['log_odds']:.4f}. "
            "These should match closely, which confirms the explanation covers the full prediction."
        )
    st.caption("SHAP explains the model's behaviour, not the true medical cause of disease.")


def page_performance():
    st.title("Model Performance")
    metrics = load_metrics()
    if metrics is None:
        st.info("No metrics file found. Run `python train_model.py` to generate actual results.")
        return

    lr = metrics["logistic_regression_test"]
    st.caption(
        f"Held-out TEST set only: {lr['n_samples']} patients (20% of the data, never used for training "
        f"or tuning). Threshold = {lr['threshold']}. Generated {metrics['generated_at']}."
    )
    st.markdown(
        "**Why accuracy alone can mislead:** in medicine, missing a sick patient (a false negative) can be far "
        "more harmful than a false alarm. So sensitivity (recall), specificity, and the confusion matrix "
        "are shown together with accuracy."
    )

    cols = st.columns(3)
    cols[0].metric("Accuracy", f"{lr['accuracy']:.3f}")
    cols[1].metric("Precision", f"{lr['precision']:.3f}")
    cols[2].metric("Recall / sensitivity", f"{lr['recall_sensitivity']:.3f}")
    cols = st.columns(3)
    cols[0].metric("Specificity", f"{lr['specificity']:.3f}")
    cols[1].metric("F1-score", f"{lr['f1']:.3f}")
    cols[2].metric("ROC-AUC", f"{lr['roc_auc']:.3f}")

    cm = lr["confusion_matrix"]
    st.subheader("Confusion matrix (test set)")
    st.table(pd.DataFrame(
        [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
        index=["Actual: no disease (0)", "Actual: disease (1)"],
        columns=["Predicted: 0", "Predicted: 1"],
    ))
    st.caption(f"False negatives (missed disease cases): {cm['fn']}. False positives: {cm['fp']}.")

    c1, c2 = st.columns(2)
    if (RESULTS_DIR / "confusion_matrix.png").exists():
        c1.image(str(RESULTS_DIR / "confusion_matrix.png"))
    if (RESULTS_DIR / "roc_curve.png").exists():
        c2.image(str(RESULTS_DIR / "roc_curve.png"))

    cv = metrics["cross_validation_train_only"]
    st.subheader("Stability check (5-fold cross-validation on training data only)")
    st.write(
        f"Accuracy: {cv['accuracy_mean']:.3f} ± {cv['accuracy_std']:.3f} | "
        f"ROC-AUC: {cv['roc_auc_mean']:.3f} ± {cv['roc_auc_std']:.3f}"
    )

    rf = metrics["random_forest_test"]
    st.subheader("Comparison with Random Forest (same test set)")
    st.table(pd.DataFrame({
        "Model": ["Logistic Regression (used in app)", "Random Forest (comparison only)"],
        "Accuracy": [lr["accuracy"], rf["accuracy"]],
        "Recall / sensitivity": [lr["recall_sensitivity"], rf["recall_sensitivity"]],
        "Specificity": [lr["specificity"], rf["specificity"]],
        "ROC-AUC": [lr["roc_auc"], rf["roc_auc"]],
    }).round(3))

    st.subheader("Global feature importance (SHAP)")
    if (RESULTS_DIR / "shap_global_importance.png").exists():
        st.image(str(RESULTS_DIR / "shap_global_importance.png"), width=520)
    st.caption(
        f"The test set has only {lr['n_samples']} patients, so these estimates are noisy. "
        "Results come from a single split and should be treated as a prototype evaluation."
    )


def page_about():
    st.title("About the Project")
    summary = dataset_summary(load_cleveland())
    st.markdown(f"""
**Problem.** Clinicians need predictions they can question. A bare score gives no reason,
so this prototype pairs a prediction with feature-level explanations.

**Dataset.** UCI Heart Disease, Cleveland database (`processed.cleveland.data`):
{summary['rows']} records, {summary['features']} predictive features
(the dataset's 13th input column, sex, is kept only as patient metadata and is not a model feature).
The original diagnosis column (`num`) is converted to a binary target: **0 = no heart disease**,
**1 = heart disease** (any value 1-4 in the original column).
Missing values ("?") are present in {summary['rows_with_any_missing']} rows (columns `ca` and `thal`).

**Method.**
- Median imputation (numeric) and most-frequent imputation (categorical), fitted on the training split only.
- Standard scaling for numeric features and one-hot encoding for coded categories.
- Logistic Regression baseline (Phase-I methodology), with Random Forest as a comparison.
- Stratified 80/20 split, fixed random seed 42. The test set is used once for the final evaluation.
- SHAP `LinearExplainer` for per-patient and global explanations.
- **Gender policy.** Gender is collected as patient metadata for record completeness, but it is intentionally
  excluded from the predictive model and SHAP explanations. Therefore, changing Gender alone does not affect
  the predicted probability or explanation. This does not by itself guarantee overall model fairness: other
  features can still correlate with gender, and the dataset is small and from one population.

**Limitations.**
- Small, single-centre, historical dataset (303 records) from one population.
- The target describes angiographic narrowing, not a future event or a general risk score.
- Only one train/test split; no external validation.
- Explanations describe the model, not the biology of disease.
- Not clinically validated and not approved for medical use.

**Future scope.** Explainable Boosting Machine (EBM) is a possible future alternative, but it is **not used
in this version**. Changing the algorithm requires supervisor approval. Other future work:
external validation on a second dataset, calibration checks, and a user study of the explanations.
    """)
    st.warning(DISCLAIMER)


PAGES = {
    "Home": page_home,
    "Patient Input": page_patient_input,
    "Explain This Prediction": page_explain,
    "Model Performance": page_performance,
    "About the Project": page_about,
}

st.set_page_config(page_title="Explainable Heart Disease Prototype", layout="wide")
choice = st.sidebar.radio("Navigate", list(PAGES.keys()))
PAGES[choice]()
