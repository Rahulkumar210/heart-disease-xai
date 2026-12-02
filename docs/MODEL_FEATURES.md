# Model feature list

## Predictive features (12) - the only inputs to Logistic Regression, Random Forest comparison, and SHAP

| Feature | Meaning | Type in model |
|---|---|---|
| age | Age in years | numeric (scaled) |
| trestbps | Resting blood pressure (mm Hg) | numeric (scaled) |
| chol | Serum cholesterol (mg/dl) | numeric (scaled) |
| fbs | Fasting blood sugar > 120 mg/dl (0/1) | numeric (binary, scaled) |
| thalach | Maximum heart rate achieved (bpm) | numeric (scaled) |
| exang | Exercise-induced angina (0/1) | numeric (binary, scaled) |
| oldpeak | ST depression induced by exercise | numeric (scaled) |
| ca | Major vessels coloured by fluoroscopy (0-3) | numeric (scaled) |
| cp | Chest pain type (1-4) | one-hot |
| restecg | Resting ECG result (0-2) | one-hot |
| slope | Slope of peak exercise ST segment (1-3) | one-hot |
| thal | Thalassemia test result (3, 6, 7) | one-hot |

After preprocessing this gives 21 transformed columns (8 numeric + 13 one-hot).

## Patient metadata (not model features)

| Field | Where it lives | Used by model / SHAP? |
|---|---|---|
| Gender (Male / Female); dataset column `sex` | Patient Input form -> `PatientRecord.metadata["gender"]` | **No.** Never passed to training, preprocessing, prediction, feature selection, or local/global SHAP |

The dataset column `sex` remains in the loaded DataFrame (dataset handling is unchanged) but
`src/data.py` removes it from `X` before the split. `validate_model_input()` rejects any frame
containing `sex`/`gender` before prediction or SHAP.

Previously (archived, superseded): the Gender-inclusive model used 13 features including `sex`.
