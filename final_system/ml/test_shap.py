from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR / "final_system" / "models"
    / "failure_diagnosis_xgboost.joblib"
)

DATA_PATH = (
    BASE_DIR / "final_system" / "data"
    / "real_evaluation.csv"
)

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# Load the trained model and evaluation data
bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]

preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["classifier"]

data = pd.read_csv(DATA_PATH)
X = data[FEATURES]

X_transformed = preprocessor.transform(X)

# Calculate SHAP values
explainer = shap.TreeExplainer(classifier)
explanation = explainer(X_transformed)

values = explanation.values
base_values = np.asarray(explanation.base_values)

# Check SHAP output dimensions
if values.ndim != 3:
    raise RuntimeError(f"Unexpected SHAP shape: {values.shape}")

n_samples = len(X)
n_features = X_transformed.shape[1]
n_classes = len(bundle["failure_types"])

if values.shape == (n_samples, n_classes, n_features):
    values = np.transpose(values, (0, 2, 1))
elif values.shape != (n_samples, n_features, n_classes):
    raise RuntimeError(f"Unexpected SHAP dimensions: {values.shape}")

# Reconstruct model outputs using SHAP
shap_sums = values.sum(axis=1)

if base_values.ndim == 1:
    reconstructed = shap_sums + base_values
elif base_values.shape == (n_samples, n_classes):
    reconstructed = shap_sums + base_values
else:
    raise RuntimeError(f"Unexpected base values: {base_values.shape}")

# Compare against XGBoost raw model scores (margins)
import xgboost as xgb

raw_scores = classifier.get_booster().predict(
    xgb.DMatrix(X_transformed),
    output_margin=True,
)

if raw_scores.shape != reconstructed.shape:
    raise RuntimeError(
        f"Shape mismatch: {raw_scores.shape} vs {reconstructed.shape}"
    )

absolute_errors = np.abs(reconstructed - raw_scores)
max_error = float(absolute_errors.max())
mean_error = float(absolute_errors.mean())

tolerance = 1e-4
passed = bool(np.allclose(
    reconstructed, raw_scores,
    atol=tolerance, rtol=1e-5
))

print("=" * 60)
print("SHAP ADDITIVITY TEST")
print("=" * 60)
print(f"Evaluation samples: {n_samples}")
print(f"Features: {n_features}")
print(f"Failure classes: {n_classes}")
print(f"Maximum absolute error: {max_error:.10f}")
print(f"Mean absolute error: {mean_error:.10f}")
print(f"Tolerance (absolute): {tolerance}")
print(f"Result: {'PASS' if passed else 'FAIL'}")
# ============================================================
# SHAP EXPLANATION STABILITY TEST
# ============================================================

print("\n" + "=" * 60)
print("SHAP EXPLANATION STABILITY TEST")
print("=" * 60)

# Recalculate SHAP values for the same evaluation data
second_explanation = explainer(X_transformed)
second_values = second_explanation.values

# Normalize dimensions if necessary
if second_values.shape == (n_samples, n_classes, n_features):
    second_values = np.transpose(second_values, (0, 2, 1))
elif second_values.shape != (n_samples, n_features, n_classes):
    raise RuntimeError(
        f"Unexpected SHAP dimensions: {second_values.shape}"
    )

# Compare first and second SHAP calculations
stability_errors = np.abs(values - second_values)

max_stability_error = float(stability_errors.max())
mean_stability_error = float(stability_errors.mean())

stability_tolerance = 1e-6

stability_passed = bool(
    np.allclose(
        values,
        second_values,
        atol=stability_tolerance,
        rtol=1e-6,
    )
)

print(f"Evaluation samples: {n_samples}")
print(f"Features: {n_features}")
print(f"Failure classes: {n_classes}")
print(f"Maximum stability error: {max_stability_error:.10f}")
print(f"Mean stability error: {mean_stability_error:.10f}")
print(f"Tolerance: {stability_tolerance}")
print(
    f"Result: {'PASS' if stability_passed else 'FAIL'}"
)