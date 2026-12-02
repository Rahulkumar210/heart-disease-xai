"""Load, validate and split the UCI Cleveland Heart Disease dataset.

Dataset file: data/processed.cleveland.data
  - 303 patient records, 14 columns, no header row, comma separated.
  - Missing values are written as "?" in the file.
  - The last column ("num") is the angiographic diagnosis:
        0    = no heart disease (< 50% narrowing)
        1-4  = heart disease (> 50% narrowing; 1-4 are severity levels in UCI)
  - This project converts it to a binary target:
        target = 0 if num == 0, otherwise target = 1.

GENDER POLICY (strict separation of metadata and predictive features)
  - The raw file has 13 input columns. One of them, ``sex``, is PATIENT METADATA:
    it is kept in the loaded DataFrame (dataset handling is unchanged) and in the
    Patient Input form, but it is NOT a predictive feature.
  - The 12 remaining columns are the approved PREDICTIVE_FEATURES. Only these are
    ever passed to model training, preprocessing, prediction, feature selection
    and SHAP (local and global).
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed.cleveland.data"

RANDOM_STATE = 42
TEST_SIZE = 0.20

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
RAW_INPUT_COLUMNS = COLUMNS[:-1]  # all 13 raw input columns, including metadata

# Patient metadata: collected and stored, but NEVER given to the model or SHAP.
# "sex" is the dataset column behind the Gender field.
METADATA_FEATURES = ["sex"]
# Names that must never appear in model input (dataset code and UI label variants).
FORBIDDEN_MODEL_INPUT_NAMES = {"sex", "gender"}

# The approved clinical measurements used by the Logistic Regression model.
PREDICTIVE_FEATURES = [c for c in RAW_INPUT_COLUMNS if c not in METADATA_FEATURES]
# Backward-compatible name used across the project: FEATURES == the predictive features only.
FEATURES = PREDICTIVE_FEATURES

# Allowed values of the Gender metadata field in the Patient Input form.
GENDER_OPTIONS = ("Male", "Female")
RAW_TARGET = "num"
TARGET = "target"

# Nominal codes: these are one-hot encoded in the model.
CATEGORICAL_FEATURES = ["cp", "restecg", "slope", "thal"]
# Everything else is numeric (binary 0/1 features are kept as numbers).
NUMERIC_FEATURES = [f for f in FEATURES if f not in CATEGORICAL_FEATURES]

# Meanings of the coded values (from heart-disease.names in the UCI archive).
CODE_LABELS = {
    "cp": {1: "Typical angina", 2: "Atypical angina",
           3: "Non-anginal pain", 4: "Asymptomatic"},
    "restecg": {0: "Normal", 1: "ST-T wave abnormality",
                2: "Left ventricular hypertrophy"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
    "fbs": {0: "No (120 mg/dl or less)", 1: "Yes (above 120 mg/dl)"},
    "exang": {0: "No", 1: "Yes"},
}


def validate_model_input(X: pd.DataFrame) -> pd.DataFrame:
    """Strict guard: model code may only receive the approved predictive features.

    Raises ValueError if the frame contains Gender/sex (or any other column that is not
    an approved predictive feature), or if an approved feature is missing. Returns the
    frame with columns in the canonical order.
    """
    columns = list(X.columns)
    leaked = [c for c in columns if str(c).lower() in FORBIDDEN_MODEL_INPUT_NAMES]
    if leaked:
        raise ValueError(
            f"Patient metadata {leaked} must not be passed to the model. "
            "Gender is stored as metadata only and is excluded from prediction and SHAP."
        )
    unexpected = [c for c in columns if c not in PREDICTIVE_FEATURES]
    if unexpected:
        raise ValueError(f"Columns {unexpected} are not approved predictive features.")
    missing = [c for c in PREDICTIVE_FEATURES if c not in columns]
    if missing:
        raise ValueError(f"Missing predictive features: {missing}.")
    return X[PREDICTIVE_FEATURES]


def load_cleveland(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the file, check its structure, and add the binary target column."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place processed.cleveland.data in the data/ folder."
        )

    df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")

    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"Expected {len(COLUMNS)} columns, found {df.shape[1]}.")
    if df[RAW_TARGET].isna().any():
        raise ValueError("The diagnosis column 'num' must not contain missing values.")
    bad_labels = set(df[RAW_TARGET].unique()) - {0, 1, 2, 3, 4}
    if bad_labels:
        raise ValueError(f"Unexpected diagnosis labels: {sorted(bad_labels)}")

    df[RAW_TARGET] = df[RAW_TARGET].astype(int)
    df[TARGET] = (df[RAW_TARGET] > 0).astype(int)
    return df


def dataset_summary(df: pd.DataFrame) -> dict:
    """Simple facts about the data, used for display and reporting."""
    return {
        "rows": int(len(df)),
        "features": len(FEATURES),
        "predictive_features": list(FEATURES),
        "metadata_columns_excluded_from_model": list(METADATA_FEATURES),
        "missing_values_per_column": {c: int(v) for c, v in df[FEATURES].isna().sum().items()},
        "rows_with_any_missing": int(df[FEATURES].isna().any(axis=1).sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "raw_label_counts": {int(k): int(v) for k, v in df[RAW_TARGET].value_counts().sort_index().items()},
        "binary_target_counts": {int(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
    }


def make_split(df: pd.DataFrame):
    """Stratified 80/20 train-test split with a fixed seed (reproducible).

    X contains ONLY the predictive features (no Gender/sex). The split depends only on the
    row count, the target and the seed, so the train/test rows are identical to the
    previous Gender-inclusive version of this project.
    """
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
