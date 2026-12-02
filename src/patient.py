"""Patient records: metadata (Gender) is kept apart from the model's clinical inputs.

A PatientRecord has two completely separate parts:
  - ``metadata``: non-predictive information such as Gender. Stored and displayed only.
  - ``clinical``: a one-row DataFrame holding ONLY the approved predictive features.

Only ``clinical`` is ever given to the prediction and SHAP functions. Gender never
enters the model input pipeline.
"""

from dataclasses import dataclass, field

import pandas as pd

from src.data import FEATURES, FORBIDDEN_MODEL_INPUT_NAMES, GENDER_OPTIONS, validate_model_input
from src.explain import explain_patient


@dataclass(frozen=True)
class PatientRecord:
    metadata: dict = field(default_factory=dict)   # e.g. {"gender": "Female"}
    clinical: pd.DataFrame = None                  # one row, columns == FEATURES


def build_patient_record(gender: str, clinical_values: dict) -> PatientRecord:
    """Split a submitted form into metadata and model-ready clinical features.

    ``gender`` must be one of GENDER_OPTIONS. ``clinical_values`` must contain exactly the
    approved predictive features; Gender/sex inside it is rejected, so it cannot sneak in.
    """
    if gender not in GENDER_OPTIONS:
        raise ValueError(f"Gender must be one of {GENDER_OPTIONS}, got {gender!r}.")

    leaked = [k for k in clinical_values if str(k).lower() in FORBIDDEN_MODEL_INPUT_NAMES]
    if leaked:
        raise ValueError(f"{leaked} belongs in patient metadata, not in the clinical measurements.")
    unexpected = [k for k in clinical_values if k not in FEATURES]
    if unexpected:
        raise ValueError(f"Unexpected clinical fields: {unexpected}.")
    missing = [k for k in FEATURES if k not in clinical_values]
    if missing:
        raise ValueError(f"Missing clinical fields: {missing}.")

    clinical = pd.DataFrame([{k: clinical_values[k] for k in FEATURES}], columns=FEATURES).astype(float)
    return PatientRecord(metadata={"gender": gender}, clinical=clinical)


def predict_for_record(pipeline, explainer, transformed_names, record: PatientRecord) -> dict:
    """Prediction + SHAP for a record. Uses ``record.clinical`` only; metadata is not read."""
    clinical = validate_model_input(record.clinical)
    return explain_patient(pipeline, explainer, transformed_names, clinical)
