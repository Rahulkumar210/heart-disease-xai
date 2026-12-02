"""Build the Logistic Regression pipeline (preprocessing + classifier).

Everything that learns from data (median/mode imputation, scaling,
one-hot column names, the model weights) lives inside one scikit-learn
Pipeline. It is fitted on the TRAINING split only, which prevents data
leakage from the test set.

Only the approved predictive features (src.data.FEATURES) are selected by the
preprocessor. Gender / ``sex`` is patient metadata and is not part of any pipeline here.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE


def build_preprocessor() -> ColumnTransformer:
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_steps, NUMERIC_FEATURES),
        ("cat", categorical_steps, CATEGORICAL_FEATURES),
    ], remainder="drop")


def build_logistic_regression_pipeline() -> Pipeline:
    """Phase-I methodology: Logistic Regression baseline."""
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def build_random_forest_pipeline() -> Pipeline:
    """Optional comparison model (Phase-I: 'optionally extending to Random Forest')."""
    from sklearn.ensemble import RandomForestClassifier

    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)),
    ])
