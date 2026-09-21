from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    BASE_DIR
    / "final_system"
    / "data"
)

TRAIN_PATH = (
    DATA_DIR
    / "balanced_train_5000.csv"
)

EVALUATION_PATH = (
    DATA_DIR
    / "real_evaluation.csv"
)

MODEL_DIR = (
    BASE_DIR
    / "final_system"
    / "models"
)

RESULTS_DIR = (
    BASE_DIR
    / "final_system"
    / "results"
    / "final_model"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# FEATURES
# ============================================================

FEATURE_COLS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

NUMERIC_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

CATEGORICAL_COLS = [
    "Type",
]

FAILURE_TYPES = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


# IMPORTANT:
# This mapping is intentionally identical to
# 02_compare_models.py.

LABEL_TO_ID = {
    "TWF": 0,
    "HDF": 1,
    "PWF": 2,
    "OSF": 3,
    "RNF": 4,
}

ID_TO_LABEL = {
    value: key
    for key, value in LABEL_TO_ID.items()
}


# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 80)
print("FINAL SYSTEM - TRAIN FINAL MULTICLASS MODEL")
print("=" * 80)

train_df = pd.read_csv(
    TRAIN_PATH
)

evaluation_df = pd.read_csv(
    EVALUATION_PATH
)


print(
    f"\nTraining records: "
    f"{len(train_df)}"
)

print(
    f"Evaluation records: "
    f"{len(evaluation_df)}"
)


print("\nTraining distribution:")

print(
    train_df["FailureType"]
    .value_counts()
    .reindex(FAILURE_TYPES)
)


print("\nEvaluation distribution:")

print(
    evaluation_df["FailureType"]
    .value_counts()
    .reindex(FAILURE_TYPES)
)


# ============================================================
# 2. PREPARE FEATURES AND TARGET
# ============================================================

X_train = train_df[
    FEATURE_COLS
].copy()

X_evaluation = evaluation_df[
    FEATURE_COLS
].copy()


y_train_text = train_df[
    "FailureType"
].copy()

y_evaluation_text = evaluation_df[
    "FailureType"
].copy()


# ============================================================
# 3. ENCODE TARGET EXACTLY LIKE 02_compare_models.py
# ============================================================

y_train = y_train_text.map(
    LABEL_TO_ID
)

y_evaluation = y_evaluation_text.map(
    LABEL_TO_ID
)


if y_train.isna().any():
    raise ValueError(
        "Unknown failure label found "
        "in training data."
    )

if y_evaluation.isna().any():
    raise ValueError(
        "Unknown failure label found "
        "in evaluation data."
    )


print("\nLabel mapping used by XGBoost:")

for failure_type in FAILURE_TYPES:

    print(
        f"{LABEL_TO_ID[failure_type]} "
        f"-> {failure_type}"
    )


# ============================================================
# 4. PREPROCESSOR
# ============================================================

# IMPORTANT:
# This is intentionally identical to the preprocessor
# used in 02_compare_models.py.
#
# Numeric columns come first.
# Product Type is One-Hot Encoded second.

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            "passthrough",
            NUMERIC_COLS,
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
            CATEGORICAL_COLS,
        ),
    ]
)


# ============================================================
# 5. FINAL XGBOOST MODEL
# ============================================================

# IMPORTANT:
# These parameters are identical to
# 02_compare_models.py.

xgb_model = XGBClassifier(
    objective="multi:softprob",
    num_class=5,
    n_estimators=250,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=RANDOM_STATE,
    eval_metric="mlogloss",
    n_jobs=-1,
)


# ============================================================
# 6. BUILD PIPELINE
# ============================================================

final_pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "classifier",
            xgb_model,
        ),
    ]
)


# ============================================================
# 7. TRAIN
# ============================================================

print("\n" + "=" * 80)
print("TRAINING FINAL XGBOOST MODEL")
print("=" * 80)

final_pipeline.fit(
    X_train,
    y_train,
)

print(
    "\n✓ Training complete."
)


# ============================================================
# 8. PREDICT
# ============================================================

y_pred = final_pipeline.predict(
    X_evaluation
)

y_pred = y_pred.astype(int)


# ============================================================
# 9. METRICS
# ============================================================

accuracy = accuracy_score(
    y_evaluation,
    y_pred,
)

macro_precision = precision_score(
    y_evaluation,
    y_pred,
    average="macro",
    zero_division=0,
)

macro_recall = recall_score(
    y_evaluation,
    y_pred,
    average="macro",
    zero_division=0,
)

macro_f1 = f1_score(
    y_evaluation,
    y_pred,
    average="macro",
    zero_division=0,
)

weighted_f1 = f1_score(
    y_evaluation,
    y_pred,
    average="weighted",
    zero_division=0,
)


print("\n" + "=" * 80)
print("FINAL MODEL PERFORMANCE")
print("=" * 80)


print(
    f"\nAccuracy        : "
    f"{accuracy:.6f}"
)

print(
    f"Macro Precision : "
    f"{macro_precision:.6f}"
)

print(
    f"Macro Recall    : "
    f"{macro_recall:.6f}"
)

print(
    f"Macro F1        : "
    f"{macro_f1:.6f}"
)

print(
    f"Weighted F1     : "
    f"{weighted_f1:.6f}"
)


# ============================================================
# 10. CLASSIFICATION REPORT
# ============================================================

evaluation_labels = list(
    range(5)
)

print("\nClassification Report:")

report_text = classification_report(
    y_evaluation,
    y_pred,
    labels=evaluation_labels,
    target_names=FAILURE_TYPES,
    digits=4,
    zero_division=0,
)

print(
    report_text
)


# ============================================================
# 11. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_evaluation,
    y_pred,
    labels=evaluation_labels,
)

cm_df = pd.DataFrame(
    cm,
    index=[
        f"Actual_{x}"
        for x in FAILURE_TYPES
    ],
    columns=[
        f"Predicted_{x}"
        for x in FAILURE_TYPES
    ],
)


print("\nConfusion Matrix:")

print(
    cm_df
)


# ============================================================
# 12. REPRODUCIBILITY CHECK
# ============================================================

# Expected values from:
# 02_compare_models.py
#
# XGBoost + SMOTENC 5K

EXPECTED_ACCURACY = 0.950617
EXPECTED_MACRO_F1 = 0.940585
EXPECTED_WEIGHTED_F1 = 0.949613


accuracy_matches = (
    abs(
        accuracy
        - EXPECTED_ACCURACY
    )
    < 0.0001
)

macro_f1_matches = (
    abs(
        macro_f1
        - EXPECTED_MACRO_F1
    )
    < 0.0001
)

weighted_f1_matches = (
    abs(
        weighted_f1
        - EXPECTED_WEIGHTED_F1
    )
    < 0.0001
)


print("\n" + "=" * 80)
print("REPRODUCIBILITY CHECK")
print("=" * 80)


if (
    accuracy_matches
    and macro_f1_matches
    and weighted_f1_matches
):

    print(
        "\n✓ Final model exactly reproduces "
        "the selected configuration "
        "from 02_compare_models.py."
    )

else:

    print(
        "\nWARNING:"
    )

    print(
        "The final model still differs "
        "from 02_compare_models.py."
    )

    print("\nExpected:")

    print(
        f"Accuracy    = "
        f"{EXPECTED_ACCURACY:.6f}"
    )

    print(
        f"Macro F1    = "
        f"{EXPECTED_MACRO_F1:.6f}"
    )

    print(
        f"Weighted F1 = "
        f"{EXPECTED_WEIGHTED_F1:.6f}"
    )

    print("\nActual:")

    print(
        f"Accuracy    = "
        f"{accuracy:.6f}"
    )

    print(
        f"Macro F1    = "
        f"{macro_f1:.6f}"
    )

    print(
        f"Weighted F1 = "
        f"{weighted_f1:.6f}"
    )

    raise RuntimeError(
        "Reproducibility check failed. "
        "Model will not be saved."
    )


# ============================================================
# 13. SAVE FINAL MODEL BUNDLE
# ============================================================

MODEL_PATH = (
    MODEL_DIR
    / "failure_diagnosis_xgboost.joblib"
)


# Save the trained pipeline together with the exact
# label mappings needed by the future API.

model_bundle = {
    "pipeline": final_pipeline,
    "label_to_id": LABEL_TO_ID,
    "id_to_label": ID_TO_LABEL,
    "feature_columns": FEATURE_COLS,
    "numeric_columns": NUMERIC_COLS,
    "categorical_columns": CATEGORICAL_COLS,
    "failure_types": FAILURE_TYPES,
}


joblib.dump(
    model_bundle,
    MODEL_PATH,
)

print(
    "\n✓ Final model bundle saved."
)


# ============================================================
# 14. SAVE CONFUSION MATRIX
# ============================================================

cm_path = (
    RESULTS_DIR
    / "confusion_matrix.csv"
)

cm_df.to_csv(
    cm_path
)


# ============================================================
# 15. SAVE CLASSIFICATION REPORT
# ============================================================

report_dict = classification_report(
    y_evaluation,
    y_pred,
    labels=evaluation_labels,
    target_names=FAILURE_TYPES,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(
    report_dict
).transpose()

report_path = (
    RESULTS_DIR
    / "classification_report.csv"
)

report_df.to_csv(
    report_path
)


# ============================================================
# 16. SAVE METADATA AND METRICS
# ============================================================

metrics = {
    "model": "XGBoost",
    "task": "Multiclass Failure Diagnosis",
    "training_method": "SMOTENC 5K",
    "training_records": int(
        len(train_df)
    ),
    "evaluation_records": int(
        len(evaluation_df)
    ),
    "accuracy": float(
        accuracy
    ),
    "macro_precision": float(
        macro_precision
    ),
    "macro_recall": float(
        macro_recall
    ),
    "macro_f1": float(
        macro_f1
    ),
    "weighted_f1": float(
        weighted_f1
    ),
    "features": FEATURE_COLS,
    "failure_types": FAILURE_TYPES,
    "label_to_id": LABEL_TO_ID,
    "id_to_label": {
        str(key): value
        for key, value
        in ID_TO_LABEL.items()
    },
    "random_state": RANDOM_STATE,
    "xgboost_parameters": {
        "objective": "multi:softprob",
        "num_class": 5,
        "n_estimators": 250,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "eval_metric": "mlogloss",
        "n_jobs": -1,
    },
}


metrics_path = (
    RESULTS_DIR
    / "final_model_metrics.json"
)


with open(
    metrics_path,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        metrics,
        file,
        indent=4,
    )


# ============================================================
# 17. LOAD SAVED MODEL
# ============================================================

print("\n" + "=" * 80)
print("SAVED MODEL CHECK")
print("=" * 80)


loaded_bundle = joblib.load(
    MODEL_PATH
)

loaded_pipeline = loaded_bundle[
    "pipeline"
]

loaded_id_to_label = loaded_bundle[
    "id_to_label"
]


loaded_predictions = (
    loaded_pipeline.predict(
        X_evaluation
    )
    .astype(int)
)


same_predictions = (
    y_pred
    == loaded_predictions
).all()


if same_predictions:

    print(
        "\n✓ Saved model loaded successfully."
    )

    print(
        "✓ Loaded model produces "
        "identical predictions."
    )

else:

    raise RuntimeError(
        "Saved model predictions do not "
        "match the trained model."
    )


# ============================================================
# 18. SINGLE SAMPLE API-STYLE TEST
# ============================================================

sample = X_evaluation.iloc[
    [0]
].copy()


sample_prediction_id = int(
    loaded_pipeline.predict(
        sample
    )[0]
)


sample_prediction = (
    loaded_id_to_label[
        sample_prediction_id
    ]
)


sample_probabilities = (
    loaded_pipeline.predict_proba(
        sample
    )[0]
)


sample_confidence = float(
    sample_probabilities[
        sample_prediction_id
    ]
)


print("\n" + "=" * 80)
print("SINGLE SAMPLE TEST")
print("=" * 80)


print("\nInput:")

print(
    sample.to_string(
        index=False
    )
)


print(
    f"\nPredicted class ID: "
    f"{sample_prediction_id}"
)

print(
    f"Predicted failure type: "
    f"{sample_prediction}"
)

print(
    f"Confidence: "
    f"{sample_confidence:.4f}"
)


# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("FINAL MODEL SAVED SUCCESSFULLY")
print("=" * 80)


print(
    f"\nModel bundle:\n"
    f"{MODEL_PATH}"
)

print(
    f"\nMetrics:\n"
    f"{metrics_path}"
)

print(
    f"\nClassification report:\n"
    f"{report_path}"
)

print(
    f"\nConfusion matrix:\n"
    f"{cm_path}"
)


print(
    "\nSaved model bundle contains:"
)

print(
    "- Numeric feature preprocessing"
)

print(
    "- Product Type One-Hot Encoding"
)

print(
    "- Final XGBoost multiclass classifier"
)

print(
    "- Exact failure label mapping"
)

print(
    "- Feature names"
)


print(
    "\nThe final multiclass diagnosis model "
    "is ready for integration."
)