import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


# =========================================================
# 0. Create folders
# =========================================================

Path("model/saved_models/failure_types").mkdir(
    parents=True,
    exist_ok=True
)

Path("results/failure_types").mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# 1. Load dataset
# =========================================================

df = pd.read_csv(
    "data/ai4i2020.csv"
)


# =========================================================
# 2. Rename columns
# =========================================================

df = df.rename(columns={
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure"
})


# =========================================================
# 3. Input features
# =========================================================

NUMERICAL_FEATURES = [
    "air_temp",
    "process_temp",
    "rpm",
    "torque",
    "tool_wear"
]

CATEGORICAL_FEATURES = [
    "Type"
]

FEATURES = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
)

X = df[FEATURES]


# =========================================================
# 4. Failure types
# =========================================================

FAILURE_TYPES = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]


# =========================================================
# 5. Shared Train / Validation / Test split
# =========================================================

# First split:
# 80% train+validation
# 20% final test

temp_indices, test_indices = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=42,
    stratify=df["machine_failure"]
)

# Second split:
# 60% train
# 20% validation
# 20% test

train_indices, val_indices = train_test_split(
    temp_indices,
    test_size=0.25,
    random_state=42,
    stratify=df.iloc[temp_indices]["machine_failure"]
)


X_train = X.iloc[train_indices]
X_val = X.iloc[val_indices]
X_test = X.iloc[test_indices]


print("Train size:", len(X_train))
print("Validation size:", len(X_val))
print("Test size:", len(X_test))


# =========================================================
# 6. Preprocessing
# =========================================================

def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "numerical",
                "passthrough",
                NUMERICAL_FEATURES
            ),
            (
                "product_type",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES
            )
        ]
    )


# =========================================================
# 7. Threshold selection function
# =========================================================

def select_best_threshold(
    y_true,
    probabilities
):

    threshold_results = []

    for threshold in np.arange(
        0.05,
        0.96,
        0.01
    ):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        threshold_results.append({
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })

    threshold_df = pd.DataFrame(
        threshold_results
    )

    best_row = threshold_df.loc[
        threshold_df["f1"].idxmax()
    ]

    return (
        float(best_row["threshold"]),
        threshold_df,
        best_row
    )


# =========================================================
# 8. Train one classifier per failure type
# =========================================================

all_results = []


for failure_type in FAILURE_TYPES:

    print("\n")
    print("=" * 60)
    print(
        f"TRAINING FAILURE TYPE: "
        f"{failure_type}"
    )
    print("=" * 60)


    # ---------------------------------------------
    # Target
    # ---------------------------------------------

    y = df[failure_type]

    y_train = y.iloc[train_indices]
    y_val = y.iloc[val_indices]
    y_test = y.iloc[test_indices]


    positive_train = int(
        (y_train == 1).sum()
    )

    negative_train = int(
        (y_train == 0).sum()
    )

    positive_val = int(
        (y_val == 1).sum()
    )

    positive_test = int(
        (y_test == 1).sum()
    )


    print(
        f"Training positives: "
        f"{positive_train}"
    )

    print(
        f"Validation positives: "
        f"{positive_val}"
    )

    print(
        f"Test positives: "
        f"{positive_test}"
    )


    # ---------------------------------------------
    # Safety check
    # ---------------------------------------------

    if positive_train == 0:

        print(
            f"Skipping {failure_type}: "
            "no positive training samples."
        )

        continue


    # ---------------------------------------------
    # Class imbalance handling
    # ---------------------------------------------

    scale_pos_weight = (
        negative_train
        / positive_train
    )


    print(
        "scale_pos_weight:",
        round(
            scale_pos_weight,
            4
        )
    )


    # ---------------------------------------------
    # Build classifier
    # ---------------------------------------------

    classifier = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss"
    )


    model = Pipeline(
        steps=[
            (
                "preprocessor",
                create_preprocessor()
            ),
            (
                "classifier",
                classifier
            )
        ]
    )


    # ---------------------------------------------
    # Train
    # ---------------------------------------------

    model.fit(
        X_train,
        y_train
    )


    # =====================================================
    # 9. Validation probabilities
    # =====================================================

    val_probabilities = (
        model.predict_proba(
            X_val
        )[:, 1]
    )


    # =====================================================
    # 10. Choose threshold using validation ONLY
    # =====================================================

    best_threshold, threshold_df, best_row = (
        select_best_threshold(
            y_val,
            val_probabilities
        )
    )


    print("\nSelected Validation Threshold:")

    print(
        f"Threshold: "
        f"{best_threshold:.2f}"
    )

    print(
        f"Validation Precision: "
        f"{best_row['precision']:.4f}"
    )

    print(
        f"Validation Recall: "
        f"{best_row['recall']:.4f}"
    )

    print(
        f"Validation F1: "
        f"{best_row['f1']:.4f}"
    )


    # Save threshold search table
    threshold_df.to_csv(
        "results/failure_types/"
        f"{failure_type}_thresholds.csv",
        index=False
    )


    # =====================================================
    # 11. Final TEST evaluation
    # =====================================================

    test_probabilities = (
        model.predict_proba(
            X_test
        )[:, 1]
    )


    test_predictions = (
        test_probabilities
        >= best_threshold
    ).astype(int)


    precision = precision_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )


    if len(np.unique(y_test)) == 2:

        roc_auc = roc_auc_score(
            y_test,
            test_probabilities
        )

        pr_auc = average_precision_score(
            y_test,
            test_probabilities
        )

    else:

        roc_auc = np.nan
        pr_auc = np.nan


    cm = confusion_matrix(
        y_test,
        test_predictions
    )


    # ---------------------------------------------
    # Print final test results
    # ---------------------------------------------

    print("\nFINAL TEST RESULTS")

    print(
        f"Threshold: "
        f"{best_threshold:.2f}"
    )

    print(
        f"Precision: "
        f"{precision:.4f}"
    )

    print(
        f"Recall:    "
        f"{recall:.4f}"
    )

    print(
        f"F1 Score:  "
        f"{f1:.4f}"
    )

    print(
        f"ROC-AUC:   "
        f"{roc_auc:.4f}"
    )

    print(
        f"PR-AUC:    "
        f"{pr_auc:.4f}"
    )


    print(
        "\nConfusion Matrix:"
    )

    print(cm)


    print(
        "\nClassification Report:"
    )

    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0
        )
    )


    # =====================================================
    # 12. Save model and threshold
    # =====================================================

    model_path = (
        "model/saved_models/"
        "failure_types/"
        f"{failure_type}_model.pkl"
    )

    threshold_path = (
        "model/saved_models/"
        "failure_types/"
        f"{failure_type}_threshold.pkl"
    )


    joblib.dump(
        model,
        model_path
    )

    joblib.dump(
        best_threshold,
        threshold_path
    )


    # =====================================================
    # 13. Store summary results
    # =====================================================

    all_results.append({
        "failure_type": failure_type,
        "train_positive": positive_train,
        "validation_positive": positive_val,
        "test_positive": positive_test,
        "scale_pos_weight": scale_pos_weight,
        "threshold": best_threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    })


# =========================================================
# 14. Save final summary
# =========================================================

results_df = pd.DataFrame(
    all_results
)


results_df.to_csv(
    "results/failure_types/"
    "failure_type_results.csv",
    index=False
)


# =========================================================
# 15. Print final summary
# =========================================================

print("\n")
print("=" * 60)
print("FAILURE TYPE SUMMARY")
print("=" * 60)

print(
    results_df.to_string(
        index=False
    )
)


print(
    "\nModels saved in:"
    "\nmodel/saved_models/failure_types/"
)

print(
    "\nResults saved in:"
    "\nresults/failure_types/"
)