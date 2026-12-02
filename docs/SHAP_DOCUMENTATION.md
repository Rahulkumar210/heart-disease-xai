# SHAP documentation

- Explainer: `shap.LinearExplainer(model, background)` on the newly trained Gender-excluded Logistic
  Regression; background = transformed training data. Values are in log-odds.
- Input to the explainer is the 21 transformed columns derived from the 12 predictive features. Gender/`sex`
  is not among them, so it cannot receive a SHAP value, and nothing is hidden at plot time: it is simply not
  in the model input pipeline.
- One-hot columns are summed back to their source feature (`cp`, `restecg`, `slope`, `thal`), giving 12 rows
  per patient.
- Reconstruction: base value + sum of contributions = the model's log-odds output (tested to 1e-6 for every
  test patient, Male and Female variants).
- Local SHAP for identical clinical inputs is identical whatever Gender is selected (tested for every test
  patient, tolerance 1e-12).
- Global SHAP = mean |SHAP| over the test set, 12 features, saved to `models/metrics.json` and
  `results/shap_global_importance.png`. Current top features: ca, thal, cp, slope, exang.
- SHAP explains the model's behaviour, not biological cause.
