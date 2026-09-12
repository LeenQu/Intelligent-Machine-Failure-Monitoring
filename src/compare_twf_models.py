import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from xgboost import XGBClassifier


# =========================================================
# 0. Create output folder
# =========================================================

Path("results/twf_model_comparison").mkdir(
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
# 3. Features and target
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

TARGET = "TWF"


X = df[FEATURES]
y = df[TARGET]


# =========================================================
# 4. Shared Train / Validation / Test split
# =========================================================

temp_indices, test_indices = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=42,
    stratify=df["machine_failure"]
)

train_indices, val_indices = train_test_split(
    temp_indices,
    test_size=0.25,
    random_state=42,
    stratify=df.iloc[temp_indices]["machine_failure"]
)


X_train = X.iloc[train_indices].copy()
X_val = X.iloc[val_indices].copy()
X_test = X.iloc[test_indices].copy()

y_train = y.iloc[train_indices].copy()
y_val = y.iloc[val_indices].copy()
y_test = y.iloc[test_indices].copy()


print("=" * 70)
print("TWF MODEL COMPARISON")
print("=" * 70)

print("\nDataset split:")
print("Train size:", len(X_train))
print("Validation size:", len(X_val))
print("Test size:", len(X_test))

print("\nTWF positives:")
print(
    "Training positives:",
    int((y_train == 1).sum())
)

print(
    "Validation positives:",
    int((y_val == 1).sum())
)

print(
    "Test positives:",
    int((y_test == 1).sum())
)


# =========================================================
# 5. Preprocessing
# =========================================================

tree_preprocessor = ColumnTransformer(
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


logistic_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            StandardScaler(),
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
# 6. Helper: threshold tuning
# =========================================================

def find_best_threshold(
    y_true,
    probabilities
):

    rows = []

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

        rows.append({
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })


    threshold_df = pd.DataFrame(
        rows
    )

    best_row = threshold_df.loc[
        threshold_df["f1"].idxmax()
    ]

    best_threshold = float(
        best_row["threshold"]
    )

    return (
        best_threshold,
        best_row,
        threshold_df
    )


# =========================================================
# 7. Class imbalance weight
# =========================================================

positive_train = int(
    (y_train == 1).sum()
)

negative_train = int(
    (y_train == 0).sum()
)

scale_pos_weight = (
    negative_train
    / positive_train
)


print(
    "\nscale_pos_weight:",
    round(
        scale_pos_weight,
        4
    )
)


# =========================================================
# 8. Define models
# =========================================================

models = {

    "XGBoost": Pipeline(
        steps=[
            (
                "preprocessor",
                tree_preprocessor
            ),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    scale_pos_weight=scale_pos_weight,
                    random_state=42,
                    eval_metric="logloss"
                )
            )
        ]
    ),


    "RandomForest": Pipeline(
        steps=[
            (
                "preprocessor",
                tree_preprocessor
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    ),


    "LogisticRegression": Pipeline(
        steps=[
            (
                "preprocessor",
                logistic_preprocessor
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=42
                )
            )
        ]
    )
}


# =========================================================
# 9. Train and evaluate
# =========================================================

all_results = []


for model_name, model in models.items():

    print("\n")
    print("=" * 70)
    print(
        f"MODEL: {model_name}"
    )
    print("=" * 70)


    # ---------------------------------------------
    # Train
    # ---------------------------------------------

    model.fit(
        X_train,
        y_train
    )


    # ---------------------------------------------
    # Validation probabilities
    # ---------------------------------------------

    val_probabilities = (
        model.predict_proba(
            X_val
        )[:, 1]
    )


    # ---------------------------------------------
    # Threshold selection
    # ---------------------------------------------

    (
        best_threshold,
        best_row,
        threshold_df
    ) = find_best_threshold(
        y_val,
        val_probabilities
    )


    print("\nValidation threshold selection:")

    print(
        f"Threshold: "
        f"{best_threshold:.2f}"
    )

    print(
        f"Precision: "
        f"{best_row['precision']:.4f}"
    )

    print(
        f"Recall:    "
        f"{best_row['recall']:.4f}"
    )

    print(
        f"F1:        "
        f"{best_row['f1']:.4f}"
    )


    threshold_df.to_csv(
        "results/twf_model_comparison/"
        f"{model_name}_thresholds.csv",
        index=False
    )


    # ---------------------------------------------
    # Test probabilities
    # ---------------------------------------------

    test_probabilities = (
        model.predict_proba(
            X_test
        )[:, 1]
    )


    test_predictions = (
        test_probabilities
        >= best_threshold
    ).astype(int)


    # ---------------------------------------------
    # Metrics
    # ---------------------------------------------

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

    roc_auc = roc_auc_score(
        y_test,
        test_probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        test_probabilities
    )

    cm = confusion_matrix(
        y_test,
        test_predictions
    )


    # ---------------------------------------------
    # Print test results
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


    # ---------------------------------------------
    # Save summary
    # ---------------------------------------------

    tn, fp, fn, tp = cm.ravel()


    all_results.append({
        "model": model_name,
        "threshold": best_threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })


# =========================================================
# 10. Final comparison table
# =========================================================

results_df = pd.DataFrame(
    all_results
)


print("\n")
print("=" * 70)
print("FINAL TWF MODEL COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


results_df.to_csv(
    "results/twf_model_comparison/"
    "twf_model_comparison.csv",
    index=False
)


# =========================================================
# 11. Best model by F1
# =========================================================

best_model_row = results_df.loc[
    results_df["f1"].idxmax()
]


print("\n" + "=" * 70)
print("BEST MODEL BY TEST F1")
print("=" * 70)

print(
    "Model:",
    best_model_row["model"]
)

print(
    "Threshold:",
    round(
        best_model_row["threshold"],
        2
    )
)

print(
    "Precision:",
    round(
        best_model_row["precision"],
        4
    )
)

print(
    "Recall:",
    round(
        best_model_row["recall"],
        4
    )
)

print(
    "F1:",
    round(
        best_model_row["f1"],
        4
    )
)

print(
    "PR-AUC:",
    round(
        best_model_row["pr_auc"],
        4
    )
)


print(
    "\nResults saved in:"
    "\nresults/twf_model_comparison/"
)