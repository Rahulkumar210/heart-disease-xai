"""Train, evaluate and save the heart disease model.

Run from the project folder:
    python train_model.py

GENDER POLICY: Gender (the dataset column "sex") is patient metadata. It is NOT a predictive
feature: it is removed before the split, so it is never used for training, preprocessing,
prediction, feature selection, or local/global SHAP. Every model fitted here (Logistic
Regression and the Random Forest comparison) is trained on the 12 predictive features only.

What it does:
  1. Loads and validates data/processed.cleveland.data
  2. Splits 80% train / 20% test (stratified, seed 42; same rows as before)
  3. Cross-validates on the TRAINING set only (5-fold) for a stability check
  4. Fits the Logistic Regression pipeline on the training set
  5. Evaluates ONCE on the untouched test set
  6. Fits a Random Forest for comparison (same split)
  7. Saves the model, metrics (JSON) and figures to models/ and results/
"""

import json
import platform
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no GUI needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.data import (
    FEATURES, FORBIDDEN_MODEL_INPUT_NAMES, METADATA_FEATURES, PROJECT_ROOT, RANDOM_STATE,
    dataset_summary, load_cleveland, make_split,
)
from src.evaluation import compute_metrics
from src.explain import build_explainer, global_importance
from src.pipeline import build_logistic_regression_pipeline, build_random_forest_pipeline

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = MODEL_DIR / "heart_model_logreg.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


def save_confusion_matrix_plot(cm: dict, path: Path) -> None:
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Blues")
    labels = ["No disease (0)", "Disease (1)"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_roc_plot(roc: dict, auc: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(roc["fpr"], roc["tpr"], label=f"Logistic Regression (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random classifier")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("ROC curve (test set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_global_importance_plot(importance: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    importance.sort_values().plot.barh(ax=ax, color="steelblue")
    ax.set_xlabel("Mean |SHAP value| (log-odds, test set)")
    ax.set_title("Global feature importance (Logistic Regression)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


GENDER_POLICY_TEXT = (
    "Gender is collected as patient metadata for record completeness, but it is intentionally "
    "excluded from the predictive model and SHAP explanations. Therefore, changing Gender alone "
    "does not affect the predicted probability or explanation."
)


def assert_gender_excluded(X_train: pd.DataFrame, model, transformed_names) -> None:
    """Fail loudly if Gender/sex reached the training data, the fitted model or SHAP inputs."""
    def is_forbidden(name: str) -> bool:
        return any(tok in str(name).lower() for tok in FORBIDDEN_MODEL_INPUT_NAMES)

    assert not any(is_forbidden(c) for c in X_train.columns), "Gender/sex found in training data"
    assert list(X_train.columns) == list(FEATURES), "Training columns differ from approved features"
    fitted_inputs = list(model.named_steps["preprocess"].feature_names_in_)
    assert fitted_inputs == list(FEATURES), "Fitted pipeline input columns differ from approved features"
    assert not any(is_forbidden(n) for n in transformed_names), "Gender/sex found in transformed features"


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    print("1) Loading dataset...")
    df = load_cleveland()
    summary = dataset_summary(df)
    print(f"   rows={summary['rows']}, predictive features={summary['features']} "
          f"(metadata excluded from model: {METADATA_FEATURES})")
    print(f"   missing values: {summary['missing_values_per_column']}")
    print(f"   raw num counts: {summary['raw_label_counts']}")
    print(f"   binary target counts (0 = no disease, 1 = disease): {summary['binary_target_counts']}")

    print("2) Splitting 80/20 (stratified, seed 42)...")
    X_train, X_test, y_train, y_test = make_split(df)
    print(f"   train={len(X_train)}, test={len(X_test)}")

    print("3) 5-fold cross-validation on TRAINING data only...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_acc = cross_val_score(build_logistic_regression_pipeline(), X_train, y_train, cv=cv, scoring="accuracy")
    cv_auc = cross_val_score(build_logistic_regression_pipeline(), X_train, y_train, cv=cv, scoring="roc_auc")
    cv_results = {
        "accuracy_mean": float(cv_acc.mean()), "accuracy_std": float(cv_acc.std()),
        "roc_auc_mean": float(cv_auc.mean()), "roc_auc_std": float(cv_auc.std()),
    }
    print(f"   CV accuracy {cv_results['accuracy_mean']:.3f} +/- {cv_results['accuracy_std']:.3f}")
    print(f"   CV ROC-AUC  {cv_results['roc_auc_mean']:.3f} +/- {cv_results['roc_auc_std']:.3f}")

    print("4) Fitting Logistic Regression on training data...")
    model = build_logistic_regression_pipeline()
    model.fit(X_train, y_train)

    print("5) Evaluating ONCE on the held-out test set...")
    test_prob = model.predict_proba(X_test)[:, 1]
    lr_metrics = compute_metrics(y_test, test_prob)
    for key in ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc"]:
        print(f"   {key:20s}: {lr_metrics[key]:.4f}")
    print(f"   confusion matrix    : {lr_metrics['confusion_matrix']}")

    print("6) Random Forest comparison (same split)...")
    rf = build_random_forest_pipeline()
    rf.fit(X_train, y_train)
    rf_metrics = compute_metrics(y_test, rf.predict_proba(X_test)[:, 1])
    print(f"   RF accuracy {rf_metrics['accuracy']:.4f}, ROC-AUC {rf_metrics['roc_auc']:.4f}")

    print("7) Computing global SHAP importance on the test set...")
    explainer, transformed_names = build_explainer(model, X_train)
    assert_gender_excluded(X_train, model, transformed_names)
    assert_gender_excluded(X_train, rf, rf.named_steps["preprocess"].get_feature_names_out())
    print("   verified: Gender/sex is absent from training data, both fitted models and SHAP inputs")
    importance = global_importance(model, explainer, transformed_names, X_test)
    print("   " + ", ".join(f"{k}={v:.3f}" for k, v in importance.head(5).items()))

    print("8) Saving model, metrics and figures...")
    joblib.dump({
        "pipeline": model,
        "features": list(FEATURES),
        "metadata_excluded": list(METADATA_FEATURES),
        "sklearn_version": sklearn.__version__,
    }, MODEL_PATH)

    metrics_payload = {
        "status": "CURRENT - Gender-excluded Logistic Regression (supersedes archived Gender-inclusive results)",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "shap": getattr(shap, "__version__", "unknown"),
        },
        "gender_policy": {
            "statement": GENDER_POLICY_TEXT,
            "gender_in_model_features": False,
            "metadata_columns_excluded_from_model": list(METADATA_FEATURES),
            "model_features": list(FEATURES),
            "note": "Excluding Gender does not by itself guarantee overall model fairness.",
        },
        "archived_gender_inclusive_results": "models/archive/metrics_gender_inclusive_SUPERSEDED.json",
        "dataset": {
            "file": "data/processed.cleveland.data",
            "source": "UCI Machine Learning Repository - Heart Disease (Cleveland database)",
            **summary,
        },
        "split": {"test_size": 0.2, "stratified": True, "random_state": RANDOM_STATE,
                  "train_rows": int(len(X_train)), "test_rows": int(len(X_test))},
        "cross_validation_train_only": cv_results,
        "logistic_regression_test": lr_metrics,
        "random_forest_test": rf_metrics,
        "global_shap_importance": {k: round(float(v), 4) for k, v in importance.items()},
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    save_confusion_matrix_plot(lr_metrics["confusion_matrix"], RESULTS_DIR / "confusion_matrix.png")
    save_roc_plot(lr_metrics["roc_curve"], lr_metrics["roc_auc"], RESULTS_DIR / "roc_curve.png")
    save_global_importance_plot(importance, RESULTS_DIR / "shap_global_importance.png")

    print(f"Done. Model: {MODEL_PATH}")
    print(f"      Metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
