from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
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

RESULT_DIR = (
    BASE_DIR
    / "final_system"
    / "results"
    / "failure_method_comparison"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RANDOM_STATE = 42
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
# HELPER: CREATE PREPROCESSOR
# ============================================================

def create_preprocessor():

    return ColumnTransformer(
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
# HELPER: CREATE XGBOOST
# ============================================================

def create_model(scale_pos_weight=None):

    classifier_params = {
        "objective": "binary:logistic",
        "n_estimators": 250,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "random_state": RANDOM_STATE,
        "eval_metric": "logloss",
        "n_jobs": -1,
    }

    if scale_pos_weight is not None:
        classifier_params[
            "scale_pos_weight"
        ] = scale_pos_weight

    classifier = XGBClassifier(
        **classifier_params
    )

    return Pipeline(
        steps=[
            (
                "preprocessor",
                create_preprocessor(),
            ),
            (
                "classifier",
                classifier,
            ),
        ]
    )


# ============================================================
# HELPER: THRESHOLD SEARCH
# ============================================================

def find_threshold(
    model,
    X_val,
    y_val,
    method_name,
):

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    rows = []

    for threshold in np.arange(
        0.10,
        0.91,
        0.01,
    ):

        threshold = round(
            float(threshold),
            2,
        )

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_val,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_val,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_val,
            predictions,
            zero_division=0,
        )

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1],
        ).ravel()

        rows.append(
            {
                "method": method_name,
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

    threshold_df = pd.DataFrame(rows)

    eligible = threshold_df[
        threshold_df["recall"]
        >= MIN_RECALL
    ].copy()

    if len(eligible) > 0:

        best_row = (
            eligible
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

    else:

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

    return (
        float(best_row["threshold"]),
        best_row,
        threshold_df,
    )


# ============================================================
# HELPER: TEST EVALUATION
# ============================================================

def evaluate_test(
    model,
    X_test,
    y_test,
    threshold,
):

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities,
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,
        "test_roc_auc": roc_auc,
        "test_pr_auc": pr_auc,
        "test_tn": int(tn),
        "test_fp": int(fp),
        "test_fn": int(fn),
        "test_tp": int(tp),
    }


# ============================================================
# LOAD ORIGINAL AI4I DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

X = df[FEATURE_COLS].copy()
y = df[TARGET].astype(int).copy()

print("=" * 80)
print("CONTROLLED STAGE 1 METHOD COMPARISON")
print("=" * 80)

print(
    f"\nOriginal dataset rows: {len(df)}"
)

print("\nTarget distribution:")
print(
    y.value_counts().sort_index()
)


# ============================================================
# ONE SHARED SPLIT
#
# BOTH METHODS USE EXACTLY THESE SAME RECORDS.
# ============================================================

X_train, X_temp, y_train, y_temp = (
    train_test_split(
        X,
        y,
        test_size=0.40,
        stratify=y,
        random_state=RANDOM_STATE,
    )
)

X_val, X_test, y_val, y_test = (
    train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )
)

print("\nSHARED DATA SPLIT")
print(
    f"Train      : {len(X_train)}"
)
print(
    f"Validation : {len(X_val)}"
)
print(
    f"Test       : {len(X_test)}"
)

print("\nOriginal training distribution:")
print(
    y_train.value_counts().sort_index()
)


# ============================================================
# METHOD A
# XGBOOST + RANDOM OVERSAMPLING
# ============================================================

print("\n" + "=" * 80)
print("METHOD A: XGBOOST + ROS")
print("=" * 80)

ros = RandomOverSampler(
    random_state=RANDOM_STATE
)

X_train_ros, y_train_ros = (
    ros.fit_resample(
        X_train,
        y_train,
    )
)

print("\nTraining distribution after ROS:")
print(
    pd.Series(y_train_ros)
    .value_counts()
    .sort_index()
)

ros_model = create_model()

print("\nTraining ROS model...")

ros_model.fit(
    X_train_ros,
    y_train_ros,
)

print("ROS training complete.")

(
    ros_threshold,
    ros_validation,
    ros_threshold_df,
) = find_threshold(
    ros_model,
    X_val,
    y_val,
    "ROS",
)

ros_test = evaluate_test(
    ros_model,
    X_test,
    y_test,
    ros_threshold,
)


# ============================================================
# METHOD B
# XGBOOST + SCALE_POS_WEIGHT
# ============================================================

print("\n" + "=" * 80)
print("METHOD B: XGBOOST + SCALE_POS_WEIGHT")
print("=" * 80)

negative_count = int(
    (y_train == 0).sum()
)

positive_count = int(
    (y_train == 1).sum()
)

scale_pos_weight = (
    negative_count
    / positive_count
)

print(
    "\nNormal training records:",
    negative_count,
)

print(
    "Failure training records:",
    positive_count,
)

print(
    "scale_pos_weight:",
    round(
        scale_pos_weight,
        4,
    ),
)

weighted_model = create_model(
    scale_pos_weight=scale_pos_weight
)

print("\nTraining weighted model...")

weighted_model.fit(
    X_train,
    y_train,
)

print("Weighted training complete.")

(
    weighted_threshold,
    weighted_validation,
    weighted_threshold_df,
) = find_threshold(
    weighted_model,
    X_val,
    y_val,
    "scale_pos_weight",
)

weighted_test = evaluate_test(
    weighted_model,
    X_test,
    y_test,
    weighted_threshold,
)


# ============================================================
# BUILD FINAL COMPARISON
# ============================================================

comparison_rows = []

comparison_rows.append(
    {
        "method":
            "XGBoost + ROS",

        "selected_threshold":
            ros_threshold,

        "validation_precision":
            float(
                ros_validation[
                    "precision"
                ]
            ),

        "validation_recall":
            float(
                ros_validation[
                    "recall"
                ]
            ),

        "validation_f1":
            float(
                ros_validation[
                    "f1"
                ]
            ),

        **ros_test,
    }
)

comparison_rows.append(
    {
        "method":
            "XGBoost + scale_pos_weight",

        "selected_threshold":
            weighted_threshold,

        "validation_precision":
            float(
                weighted_validation[
                    "precision"
                ]
            ),

        "validation_recall":
            float(
                weighted_validation[
                    "recall"
                ]
            ),

        "validation_f1":
            float(
                weighted_validation[
                    "f1"
                ]
            ),

        **weighted_test,
    }
)

comparison_df = pd.DataFrame(
    comparison_rows
)


# ============================================================
# SAVE RESULTS
# ============================================================

comparison_path = (
    RESULT_DIR
    / "method_comparison.csv"
)

threshold_path = (
    RESULT_DIR
    / "threshold_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False,
)

pd.concat(
    [
        ros_threshold_df,
        weighted_threshold_df,
    ],
    ignore_index=True,
).to_csv(
    threshold_path,
    index=False,
)


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 80)
print("FINAL CONTROLLED COMPARISON")
print("=" * 80)

for _, row in comparison_df.iterrows():

    print(
        f"\nMETHOD: "
        f"{row['method']}"
    )

    print(
        f"Selected Threshold : "
        f"{row['selected_threshold']:.2f}"
    )

    print("\nVALIDATION")

    print(
        f"Precision : "
        f"{row['validation_precision']:.4f}"
    )

    print(
        f"Recall    : "
        f"{row['validation_recall']:.4f}"
    )

    print(
        f"F1        : "
        f"{row['validation_f1']:.4f}"
    )

    print("\nTEST")

    print(
        f"Precision : "
        f"{row['test_precision']:.4f}"
    )

    print(
        f"Recall    : "
        f"{row['test_recall']:.4f}"
    )

    print(
        f"F1        : "
        f"{row['test_f1']:.4f}"
    )

    print(
        f"ROC-AUC   : "
        f"{row['test_roc_auc']:.4f}"
    )

    print(
        f"PR-AUC    : "
        f"{row['test_pr_auc']:.4f}"
    )

    print(
        f"TN/FP/FN/TP: "
        f"{int(row['test_tn'])}/"
        f"{int(row['test_fp'])}/"
        f"{int(row['test_fn'])}/"
        f"{int(row['test_tp'])}"
    )


print("\n" + "=" * 80)
print("FILES SAVED")
print("=" * 80)

print("\nComparison:")
print(comparison_path)

print("\nAll threshold results:")
print(threshold_path)

print(
    "\nControlled comparison complete."
)