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
    confusion_matrix
)

from xgboost import XGBClassifier


# =========================================================
# 0. Create output folders
# =========================================================

Path("results").mkdir(parents=True, exist_ok=True)
Path("model/saved_models").mkdir(parents=True, exist_ok=True)


# =========================================================
# 1. Load dataset
# =========================================================

df = pd.read_csv("data/ai4i2020.csv")


# Rename columns to simpler names
df = df.rename(columns={
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure"
})


# =========================================================
# 2. Features and target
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

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

TARGET = "machine_failure"

X = df[FEATURES]
y = df[TARGET]


# =========================================================
# 3. Train / Validation / Test split
# =========================================================

# First split:
# 80% train + validation
# 20% final test

X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Second split:
# 60% train
# 20% validation
# 20% test

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)


print("Train size:", len(X_train))
print("Validation size:", len(X_val))
print("Test size:", len(X_test))


# =========================================================
# 4. Handle class imbalance
# =========================================================

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count


print("\nTraining class counts:")
print("Normal:", negative_count)
print("Failure:", positive_count)
print("scale_pos_weight:", round(scale_pos_weight, 4))


# =========================================================
# 5. Preprocessing
# =========================================================

preprocessor = ColumnTransformer(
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
# 6. XGBoost model
# =========================================================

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
            preprocessor
        ),
        (
            "classifier",
            classifier
        )
    ]
)


# =========================================================
# 7. Train model
# =========================================================

print("\nTraining model...")

model.fit(
    X_train,
    y_train
)

print("Training completed.")


# =========================================================
# 8. Validation probabilities
# =========================================================

val_probabilities = model.predict_proba(
    X_val
)[:, 1]


# =========================================================
# 9. Test many thresholds
# =========================================================

threshold_results = []

for threshold in np.arange(
    0.10,
    0.91,
    0.01
):

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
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


# =========================================================
# 10. Show threshold comparison
# =========================================================

print("\n===================================")
print("THRESHOLD COMPARISON")
print("===================================")


selected_thresholds = threshold_df[
    threshold_df["threshold"].round(2).isin(
        [
            0.20,
            0.30,
            0.40,
            0.50,
            0.60,
            0.70,
            0.80,
            0.90
        ]
    )
]


print(
    selected_thresholds[
        [
            "threshold",
            "precision",
            "recall",
            "f1"
        ]
    ].to_string(index=False)
)


# =========================================================
# 11. Select threshold
# =========================================================

# Predictive maintenance priority:
# Keep recall at or above 80%.
# Among those thresholds, choose the one
# with the highest F1 score.

MIN_RECALL = 0.80


eligible_thresholds = threshold_df[
    threshold_df["recall"] >= MIN_RECALL
]


if len(eligible_thresholds) > 0:

    best_row = eligible_thresholds.loc[
        eligible_thresholds["f1"].idxmax()
    ]

else:

    # Fallback:
    # if no threshold reaches 80% recall,
    # choose the threshold with highest F1

    best_row = threshold_df.loc[
        threshold_df["f1"].idxmax()
    ]


best_threshold = float(
    best_row["threshold"]
)


print("\n===================================")
print("SELECTED VALIDATION THRESHOLD")
print("===================================")

print(
    "(Recall >= 80%, then highest F1)"
)

print(
    f"Threshold: {best_threshold:.2f}"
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
    f"F1 Score:  "
    f"{best_row['f1']:.4f}"
)


# =========================================================
# 12. Final evaluation on TEST set
# =========================================================

test_probabilities = model.predict_proba(
    X_test
)[:, 1]


test_predictions = (
    test_probabilities >= best_threshold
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


print("\n===================================")
print("FINAL TEST RESULTS")
print("===================================")

print(
    f"Threshold: {best_threshold:.2f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall:    {recall:.4f}"
)

print(
    f"F1 Score:  {f1:.4f}"
)

print(
    f"ROC-AUC:   {roc_auc:.4f}"
)

print(
    f"PR-AUC:    {pr_auc:.4f}"
)


print("\nConfusion Matrix:")

print(cm)


# =========================================================
# 13. Save threshold results
# =========================================================

threshold_df.to_csv(
    "results/threshold_results.csv",
    index=False
)


# =========================================================
# 14. Save final model
# =========================================================

joblib.dump(
    model,
    "model/saved_models/binary_failure_model.pkl"
)


# =========================================================
# 15. Save selected threshold
# =========================================================

joblib.dump(
    best_threshold,
    "model/saved_models/binary_threshold.pkl"
)


print("\nModel saved successfully.")
print("Threshold saved successfully.")

print(
    "\nSaved model:"
    "\nmodel/saved_models/"
    "binary_failure_model.pkl"
)

print(
    "\nSaved threshold:"
    "\nmodel/saved_models/"
    "binary_threshold.pkl"
)

print(
    "\nSaved threshold results:"
    "\nresults/threshold_results.csv"
)