from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from imblearn.over_sampling import RandomOverSampler
from xgboost import XGBClassifier


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"

MODEL_DIR = BASE_DIR / "final_system" / "models"
RESULT_DIR = BASE_DIR / "final_system" / "results" / "failure_detector"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "machine_failure_xgboost.joblib"
RESULT_PATH = RESULT_DIR / "failure_detector_metrics.csv"
THRESHOLD_PATH = RESULT_DIR / "threshold_search.csv"

RANDOM_STATE = 42

# Predictive-maintenance threshold requirement:
# The detector should keep validation recall at or above 80%.
MIN_RECALL = 0.80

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

CATEGORICAL_COLS = ["Type"]

TARGET = "Machine failure"


# ============================================================
# LOAD ORIGINAL DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 80)
print("STAGE 1 - MACHINE FAILURE DETECTOR")
print("=" * 80)

print(f"\nOriginal dataset rows: {len(df)}")

print("\nOriginal target distribution:")
print(df[TARGET].value_counts().sort_index())


# ============================================================
# SPLIT ORIGINAL DATA
#
# 60% Train
# 20% Validation
# 20% Test
#
# IMPORTANT:
# Split is performed BEFORE oversampling.
# ============================================================

X = df[FEATURE_COLS].copy()
y = df[TARGET].astype(int).copy()

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    stratify=y,
    random_state=RANDOM_STATE,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=RANDOM_STATE,
)

print("\nDataset split:")
print(f"Train      : {len(X_train)}")
print(f"Validation : {len(X_val)}")
print(f"Test       : {len(X_test)}")

print("\nTraining distribution BEFORE ROS:")
print(y_train.value_counts().sort_index())


# ============================================================
# RANDOM OVERSAMPLING
#
# Applied ONLY to the training set.
# Validation and test remain untouched.
# ============================================================

ros = RandomOverSampler(
    random_state=RANDOM_STATE
)

X_train_ros, y_train_ros = ros.fit_resample(
    X_train,
    y_train,
)

print("\nTraining distribution AFTER ROS:")
print(
    pd.Series(y_train_ros)
    .value_counts()
    .sort_index()
)

print(
    f"\nTraining rows after ROS: "
    f"{len(X_train_ros)}"
)


# ============================================================
# PREPROCESSING
# ============================================================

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
                handle_unknown="ignore"
            ),
            CATEGORICAL_COLS,
        ),
    ]
)


# ============================================================
# XGBOOST BINARY CLASSIFIER
# ============================================================

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "classifier",
            XGBClassifier(
                objective="binary:logistic",
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=-1,
            ),
        ),
    ]
)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\nTraining XGBoost...")

model.fit(
    X_train_ros,
    y_train_ros,
)

print("Training complete.")


# ============================================================
# VALIDATION PROBABILITIES
# ============================================================

val_prob = model.predict_proba(
    X_val
)[:, 1]


# ============================================================
# THRESHOLD SEARCH
#
# Thresholds from 0.10 to 0.90 are evaluated using
# VALIDATION DATA ONLY.
#
# Predictive-maintenance selection rule:
#
# 1. Recall must be >= 80%.
# 2. Among eligible thresholds, select highest F1.
# 3. If F1 ties, prefer higher recall.
# 4. If still tied, prefer higher threshold.
#
# The TEST set is NOT used during threshold selection.
# ============================================================

threshold_rows = []

for threshold in np.arange(
    0.10,
    0.91,
    0.01,
):

    threshold = round(
        float(threshold),
        2,
    )

    val_pred = (
        val_prob >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        val_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_val,
        val_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_val,
        val_pred,
        zero_division=0,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        val_pred,
        labels=[0, 1],
    ).ravel()

    threshold_rows.append(
        {
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }
    )


threshold_df = pd.DataFrame(
    threshold_rows
)

threshold_df.to_csv(
    THRESHOLD_PATH,
    index=False,
)


# ============================================================
# THRESHOLD SELECTION
# ============================================================

eligible_thresholds = threshold_df[
    threshold_df["recall"] >= MIN_RECALL
].copy()


if len(eligible_thresholds) > 0:

    best_row = (
        eligible_thresholds
        .sort_values(
            by=[
                "f1",
                "recall",
                "threshold",
            ],
            ascending=[
                False,
                False,
                False,
            ],
        )
        .iloc[0]
    )

    selection_method = (
        "Recall >= 80%, then highest F1"
    )

else:

    # Safety fallback:
    # If no threshold reaches the minimum recall,
    # select the threshold with the highest F1.

    best_row = (
        threshold_df
        .sort_values(
            by=[
                "f1",
                "recall",
                "threshold",
            ],
            ascending=[
                False,
                False,
                False,
            ],
        )
        .iloc[0]
    )

    selection_method = (
        "Fallback: highest F1 because no threshold "
        "reached 80% recall"
    )


best_threshold = float(
    best_row["threshold"]
)


# ============================================================
# SHOW VALIDATION THRESHOLD RESULT
# ============================================================

print("\n" + "=" * 80)
print("VALIDATION THRESHOLD SELECTION")
print("=" * 80)

print(
    f"\nSelection rule: {selection_method}"
)

print(
    f"Minimum required recall: "
    f"{MIN_RECALL:.2f}"
)

print(
    f"\nSelected threshold: "
    f"{best_threshold:.2f}"
)

print(
    f"Validation Precision : "
    f"{best_row['precision']:.4f}"
)

print(
    f"Validation Recall    : "
    f"{best_row['recall']:.4f}"
)

print(
    f"Validation F1        : "
    f"{best_row['f1']:.4f}"
)

print(
    f"Validation TN/FP/FN/TP: "
    f"{int(best_row['tn'])}/"
    f"{int(best_row['fp'])}/"
    f"{int(best_row['fn'])}/"
    f"{int(best_row['tp'])}"
)


# ============================================================
# FINAL TEST EVALUATION
#
# The threshold is now frozen.
# Test data is evaluated only after threshold selection.
# ============================================================

test_prob = model.predict_proba(
    X_test
)[:, 1]

test_pred = (
    test_prob >= best_threshold
).astype(int)


test_precision = precision_score(
    y_test,
    test_pred,
    zero_division=0,
)

test_recall = recall_score(
    y_test,
    test_pred,
    zero_division=0,
)

test_f1 = f1_score(
    y_test,
    test_pred,
    zero_division=0,
)

test_roc_auc = roc_auc_score(
    y_test,
    test_prob,
)

test_pr_auc = average_precision_score(
    y_test,
    test_prob,
)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_pred,
    labels=[0, 1],
).ravel()


# ============================================================
# PRINT FINAL TEST RESULTS
# ============================================================

print("\n" + "=" * 80)
print("FINAL TEST RESULTS")
print("=" * 80)

print(
    f"\nThreshold : "
    f"{best_threshold:.2f}"
)

print(
    f"Precision : "
    f"{test_precision:.4f}"
)

print(
    f"Recall    : "
    f"{test_recall:.4f}"
)

print(
    f"F1        : "
    f"{test_f1:.4f}"
)

print(
    f"ROC-AUC   : "
    f"{test_roc_auc:.4f}"
)

print(
    f"PR-AUC    : "
    f"{test_pr_auc:.4f}"
)

print("\nConfusion Matrix:")

print(f"TN: {tn}")
print(f"FP: {fp}")
print(f"FN: {fn}")
print(f"TP: {tp}")


# ============================================================
# SAVE FINAL METRICS
# ============================================================

metrics_df = pd.DataFrame(
    [
        {
            "threshold": best_threshold,

            "threshold_selection_rule":
                selection_method,

            "minimum_validation_recall":
                MIN_RECALL,

            "validation_precision":
                float(best_row["precision"]),

            "validation_recall":
                float(best_row["recall"]),

            "validation_f1":
                float(best_row["f1"]),

            "test_precision":
                test_precision,

            "test_recall":
                test_recall,

            "test_f1":
                test_f1,

            "test_roc_auc":
                test_roc_auc,

            "test_pr_auc":
                test_pr_auc,

            "tn":
                int(tn),

            "fp":
                int(fp),

            "fn":
                int(fn),

            "tp":
                int(tp),

            "train_original_rows":
                len(X_train),

            "train_ros_rows":
                len(X_train_ros),

            "validation_rows":
                len(X_val),

            "test_rows":
                len(X_test),
        }
    ]
)

metrics_df.to_csv(
    RESULT_PATH,
    index=False,
)


# ============================================================
# SAVE FINAL MODEL BUNDLE
#
# Saving threshold WITH the model prevents the API from
# accidentally using a different threshold later.
# ============================================================

model_bundle = {
    "pipeline": model,

    "threshold": best_threshold,

    "minimum_validation_recall":
        MIN_RECALL,

    "threshold_selection_rule":
        selection_method,

    "feature_columns":
        FEATURE_COLS,

    "target":
        TARGET,

    "training_method":
        "XGBoost + RandomOverSampler",

    "random_state":
        RANDOM_STATE,
}

joblib.dump(
    model_bundle,
    MODEL_PATH,
)


# ============================================================
# FILE SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("FILES SAVED")
print("=" * 80)

print("\nModel:")
print(MODEL_PATH)

print("\nMetrics:")
print(RESULT_PATH)

print("\nThreshold search:")
print(THRESHOLD_PATH)

print(
    "\nStage 1 training complete."
)