# Explainable AI Heart Disease Prediction (Academic Prototype)

An academic prototype of an **Explainable AI-Based Clinical Decision Support System**.
It uses a **Logistic Regression** model trained on the UCI Cleveland Heart Disease dataset,
explains each prediction with **SHAP**, and presents everything in a **Streamlit** website.

> **Gender policy.** Gender is collected as patient metadata for record completeness, but it is
> intentionally excluded from the predictive model and SHAP explanations. Therefore, changing Gender
> alone does not affect the predicted probability or explanation. This does **not** by itself guarantee
> overall model fairness (see Limitations).

> **Not a medical device.** This project is for learning and demonstration only. Its output is
> not a diagnosis, not a guaranteed future risk, and not a treatment recommendation.

## Project structure

```
heart-disease-xai/
├── app.py                  # Streamlit website (run this to use the app)
├── train_model.py          # Trains, evaluates and saves the model
├── requirements.txt        # Pinned Python packages
├── README.md
├── data/
│   └── processed.cleveland.data   # UCI Cleveland dataset (303 rows)
├── models/                 # created by train_model.py (model + metrics.json)
│   └── archive/            # ARCHIVED, SUPERSEDED Gender-inclusive metrics (do not cite as current)
├── results/                # created by train_model.py (figures)
│   └── archive/            # ARCHIVED, SUPERSEDED Gender-inclusive figures
├── docs/                   # methodology, feature list, SHAP notes, testing/verification report
├── src/
│   ├── data.py             # load/validate/split; defines metadata vs predictive features
│   ├── patient.py          # PatientRecord: Gender metadata kept apart from clinical inputs
│   ├── pipeline.py         # preprocessing + Logistic Regression pipeline (12 features)
│   ├── evaluation.py       # metric calculations
│   └── explain.py          # SHAP explanations (reject any Gender/sex input)
└── tests/
    ├── test_data.py
    ├── test_pipeline.py
    ├── test_gender_metadata.py   # Gender exclusion + Male/Female invariance
    └── test_app.py               # Streamlit AppTest (skipped if Streamlit is not installed)
```

## Dataset

- **File:** `data/processed.cleveland.data` (already included)
- **Source:** UCI Machine Learning Repository, Heart Disease, Cleveland database
- **Size:** 303 patients, 13 raw input columns, of which **12 are predictive features** and 1 (`sex`,
  shown in the app as **Gender**) is patient metadata that is kept in the data but never given to the model
- **Missing values:** written as `?`; 4 values in `ca` and 2 in `thal` (6 rows total). Handled by imputation fitted on training data only.
- **Target:** the original column `num` is 0 (no heart disease) or 1–4 (heart disease). This project uses
  `target = 1` if `num > 0`, otherwise `0`. Result: 164 no-disease, 139 disease.

If you need to download it again: https://archive.ics.uci.edu/dataset/45/heart+disease
(use `processed.cleveland.data`) and place it in the `data/` folder with that exact name.

## Setup on Windows

Use **Python 3.11 or 3.12** (3.13 is not covered by these pinned versions).
Open **Command Prompt** or **PowerShell** in the `heart-disease-xai` folder.

```bat
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

If `py -3.12` is not found, use `py -3.11` or `python`, whichever version you have installed.

## Step 1: Train the model

```bat
python train_model.py
```

This prints the dataset checks, cross-validation (training data only), the test-set metrics,
checks that Gender/`sex` is absent from the training data, fitted models and SHAP inputs, and saves:
- `models/heart_model_logreg.joblib` (the trained pipeline)
- `models/metrics.json` (all actual results)
- `results/confusion_matrix.png`, `results/roc_curve.png`, `results/shap_global_importance.png`

The split is 80% train / 20% test, stratified, with random seed 42, so results are reproducible.

## Step 2: Run the tests

```bat
python -m pytest -q
```

Expected: all tests pass. The tests check the data, the split, the metric calculations, that SHAP
contributions add up to the model's output, that Gender is excluded from training, transformed
features, prediction, local SHAP and global SHAP, and that Male and Female records with identical
clinical measurements get identical predictions and explanations. `tests/test_app.py` uses
Streamlit's headless `AppTest` (not a real browser).

## Step 3: Start the website

```bat
streamlit run app.py
```

Your browser opens at `http://localhost:8501`. Use the sidebar to move between pages:

1. **Home**: overview and disclaimer
2. **Patient Input**: choose Gender (Male/Female, stored as metadata only), enter the 12 clinical
   measurements and click **Predict**
3. **Explain This Prediction**: SHAP contributions for that patient
4. **Model Performance**: test-set metrics, confusion matrix, ROC curve, Random Forest comparison
5. **About the Project**: method, limitations, future scope

Stop the server with `Ctrl + C` in the terminal.

## Results (actual output of `train_model.py`, Gender-excluded model)

Held-out test set, 61 patients. Logistic Regression on the 12 predictive features, threshold 0.5:

| Metric | Value |
|---|---|
| Accuracy | 0.902 |
| Precision | 0.844 |
| Recall / sensitivity | 0.964 |
| Specificity | 0.848 |
| F1-score | 0.900 |
| ROC-AUC | 0.963 |

Confusion matrix: TN = 28, FP = 5, FN = 1, TP = 27.
5-fold cross-validation on the training data only: accuracy 0.826 ± 0.022, ROC-AUC 0.895 ± 0.025.

These numbers come from a single 61-patient test set and are noisy: one patient is about 1.6 percentage
points of accuracy. The test-set figures are higher than the archived Gender-inclusive run, while the
cross-validation figures are slightly lower. The differences are within what a 61-patient test set can
produce, so **do not read this as Gender removal improving the model**. Re-running `train_model.py`
reproduces the numbers, because the seed and split are fixed.

**Archived results.** The previous Gender-inclusive model (13 features) scored accuracy 0.869 and ROC-AUC 0.958
on the same test patients. Those files are in `models/archive/` and `results/archive/`, are labelled
`SUPERSEDED`, and do not describe the current model.

**Note on how the committed artifacts were produced.** See `docs/TESTING_REPORT.md`: the committed
model, metrics and figures were generated in an environment where the real `shap` package could not be
installed. Run `python train_model.py` in your own pinned environment to regenerate every artifact.

## Documentation

- `docs/METHODOLOGY.md` - data handling, metadata/feature separation, training, evaluation
- `docs/MODEL_FEATURES.md` - the 12 predictive features and the excluded metadata field
- `docs/SHAP_DOCUMENTATION.md` - how SHAP is computed and why Gender cannot appear
- `docs/TESTING_REPORT.md` - what was tested, actual results, and what was not verified

## Troubleshooting

| Problem | Fix |
|---|---|
| `Dataset not found` | Check that `data\processed.cleveland.data` exists. |
| App says the model is missing | Run `python train_model.py` first. |
| `streamlit` is not recognized | Activate the venv: `venv\Scripts\activate`. |
| `pyarrow requires NumPy 2.0` | Run `pip install -r requirements.txt` again so `pyarrow==17.0.0` is installed. |
| Install fails on `shap` or `numba` | Use Python 3.11 or 3.12, and upgrade pip with `python -m pip install --upgrade pip`. |
| Port 8501 in use | Run `streamlit run app.py --server.port 8502`. |

## Method summary

- Gender (`sex`) is patient metadata and is removed before the split; the model uses the 12 predictive features only
- Imputation (median for numeric, most-frequent for coded categories), fitted on training data only
- Standard scaling for numeric features; one-hot encoding for `cp`, `restecg`, `slope`, `thal`
- Logistic Regression baseline (Phase-I methodology); Random Forest used only for comparison (also Gender-free)
- SHAP `LinearExplainer`: each contribution is in log-odds; positive pushes toward the disease label

## Limitations

- Small, single-centre, historical dataset (303 patients); one train/test split; no external validation
- The target is angiographic narrowing (> 50%), not a future event or a general risk score
- Explanations describe the model's behaviour, not the biology of the disease
- Not clinically validated; must not be used for medical decisions
- **Excluding Gender is not a fairness guarantee.** Other features (e.g. maximum heart rate, chest pain type)
  can correlate with gender, so model behaviour can still differ between groups. No subgroup performance
  analysis was done. The dataset is small, single-centre and historical.
- Gender is collected for record completeness only; nothing in this project analyses or uses it

## Future work (not implemented)

- **Explainable Boosting Machine (EBM)** is a possible alternative model. It is **not used** in this
  version. Changing the algorithm requires supervisor approval.
- External validation on a second dataset; calibration checks; user testing of the explanations.
