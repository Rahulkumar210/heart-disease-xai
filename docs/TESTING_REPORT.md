# Testing and verification report

## Update: real-environment run (executed by the project owner) and AppTest fix

**Reported by the project owner** (Windows, Python 3.12, real pytest/Streamlit/SHAP; not executed by the
assistant): `python -m pytest -q` gave **35 passed, 4 failed, 926 warnings**.
The 35 passing tests include the model, data, SHAP and Gender-invariance tests and
`test_every_page_runs_without_exceptions`. The 4 failures were all in `tests/test_app.py`:

- `test_patient_input_keeps_gender_dropdown_with_male_and_female`
- `test_gender_is_stored_as_metadata_and_not_in_the_prediction_result`
- `test_male_and_female_give_identical_prediction_in_the_app`
- `test_explain_page_has_no_gender_row`

**Cause (test-helper bug, not an app or model defect).** `open_page()` read `at.sidebar.radio` on a newly
created `AppTest` before its first `.run()`. The element tree is empty until the first run, so Streamlit raised
`KeyError: 1`. The app itself uses a normal `st.sidebar.radio("Navigate", ...)` (no `st.navigation`).

**Fix.** `tests/test_app.py` now has `new_app()` (creates the app and runs it once) and `open_page()` uses it
before touching the sidebar. The four tests are unchanged, not skipped, and use the app's real radio and the
real prediction code. No model, data, app or metrics file was changed.

**Status of the fix: NOT YET EXECUTED by the assistant** (no Streamlit in the assistant's environment).
It is confirmed only once `python -m pytest tests/test_app.py -q` and `python -m pytest -q` are run in the
real environment. Until then treat the four AppTests as unverified.

**Warnings.** The 926 warnings are reported separately from failures and were not investigated; they have not
been attributed to this project or to a dependency.

The sections below are from the earlier sandbox pass and are superseded where they conflict with the above.

Date: 2026-12-02. Read the "What was NOT verified" section first.

## Environment limits (important)
The environment used to produce this deliverable had **no network access** and did **not** have `shap`,
`streamlit` or `pytest` installed, and its scikit-learn / NumPy / pandas versions (1.9.1 / 2.5.4 / 3.0.6)
differ from `requirements.txt` (1.5.2 / 1.26.4 / 2.2.3). To run anything, three sandbox-only stand-ins were
written **outside this project**:

- a `shap` stand-in implementing `LinearExplainer`'s exact formula for linear models
  (`phi_j = coef_j * (x_j - mean_background_j)`, base value = intercept + coef . mean_background);
- a minimal `pytest` runner (fixtures, `approx`, `raises`, `importorskip`);
- a fake `streamlit` module (MagicMock) for a smoke run of `app.py`.

Consequently `models/metrics.json` records `"shap": "SANDBOX-STUB (real shap not installed)"`, and the
saved model was pickled with scikit-learn 1.9.1. **In your own environment run:**

```bat
pip install -r requirements.txt
python train_model.py      # regenerates model, metrics.json, figures with real shap + pinned versions
python -m pytest -q        # real pytest, including tests/test_app.py (Streamlit AppTest)
```

Until you re-run `train_model.py`, a scikit-learn 1.5.2 environment may be unable to load the committed
`.joblib` (the app then shows "run train_model.py"; the saved-model tests would error on load).

## Baseline check
Before changing anything, the original Gender-inclusive pipeline was retrained in this environment. It
reproduced the original `metrics.json` test metrics exactly (accuracy 0.8689, ROC-AUC 0.9578,
TN/FP/FN/TP = 27/6/2/26), so the environment is a fair stand-in for the numerical results.

## Actual results

| Check | Result |
|---|---|
| Automated tests run (stand-in pytest runner) | **34 passed, 0 failed** (`test_data` 5, `test_pipeline` 7, `test_gender_metadata` 22) |
| `tests/test_app.py` (5 Streamlit AppTest tests) | **Not run** - Streamlit not installed; file skipped |
| Mutation check: put `sex` back into the model features | 21 of 22 Gender tests failed, so the tests do detect leakage |
| Negative control: model trained *with* `sex` | Male/Female probabilities differ (> 1e-3), so the invariance test is meaningful |
| Male vs Female, identical clinical inputs, all 61 test patients | Probabilities bit-for-bit equal; classes equal; local SHAP equal (tol 1e-12); no `sex`/`gender` key anywhere in SHAP output |
| Global SHAP | 12 features, none named sex/gender |
| SHAP reconstruction | base value + contributions = log-odds within 1e-6 for all test patients, both genders |
| Saved model | Loads, 12 input features, no Gender; predictions equal a fresh fit (1e-8) and reproduce `metrics.json` |
| Split | Test rows identical to the previous Gender-inclusive split |
| `app.py` smoke run with a **fake** Streamlit | Gender dropdown = [Male, Female]; no "sex" widget; metadata stored; Male/Female probability 0.9908120672208369 for both, same class and SHAP; model input columns = 12 features; all 5 pages executed without exception |

## New model performance (test set, 61 patients, Gender excluded)
Accuracy 0.902, precision 0.844, recall 0.964, specificity 0.848, F1 0.900, ROC-AUC 0.963;
TN/FP/FN/TP = 28/5/1/27. 5-fold CV (train only): accuracy 0.826 ± 0.022, ROC-AUC 0.895 ± 0.025.
Archived Gender-inclusive: accuracy 0.869, ROC-AUC 0.958; CV accuracy 0.843, ROC-AUC 0.907.
The test-set rise with a falling CV score is consistent with noise; no improvement is claimed.

## What was NOT verified
- Real `shap` package output, real `pytest`, real Streamlit `AppTest` (the 5 tests in `tests/test_app.py`
  are written but unexecuted, so they may need small adjustments).
- Behaviour under the pinned library versions.
- Any real-browser behaviour (layout, rendering, interaction). No browser testing was performed.
- Fairness: Gender exclusion does not guarantee fair behaviour; no subgroup analysis was done.
