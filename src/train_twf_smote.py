import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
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
from imblearn.over_sampling import SMOTE


# =========================================================
# 0. Create folders
# =========================================================

Path("model/saved_models/twf_smote").mkdir(
    parents=True,
    exist_ok=True
)

Path("results/twf_smote").mkdir(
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

# 80% train+validation
# 20% final test

temp_indices, test_indices = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=42,
    stratify=df["machine_failure"]
)

# 60% train
# 20% validation
# 20% test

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


print("=" * 60)
print("TWF WITH SMOTE EXPERIMENT")
print("=" * 60)

print("\nDataset split:")

print(
    "Train size:",
    len(X_train)
)

print(
    "Validation size:",
    len(X_val)
)

print(
    "Test size:",
    len(X_test)
)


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
                handle_unknown="ignore",
                sparse_output=False
            ),
            CATEGORICAL_FEATURES
        )
    ]
)


# IMPORTANT:
# Fit preprocessing using TRAINING data only.

X_train_processed = (
    preprocessor.fit_transform(
        X_train
    )
)

X_val_processed = (
    preprocessor.transform(
        X_val
    )
)

X_test_processed = (
    preprocessor.transform(
        X_test
    )
)


# =========================================================
# 6. Apply SMOTE ONLY to training data
# =========================================================

print("\nBefore SMOTE:")

print(
    "Class 0:",
    int((y_train == 0).sum())
)

print(
    "Class 1:",
    int((y_train == 1).sum())
)


smote = SMOTE(
    random_state=42,
    k_neighbors=5
)


X_train_smote, y_train_smote = (
    smote.fit_resample(
        X_train_processed,
        y_train
    )
)


print("\nAfter SMOTE:")

print(
    "Class 0:",
    int((y_train_smote == 0).sum())
)

print(
    "Class 1:",
    int((y_train_smote == 1).sum())
)


# =========================================================
# 7. Train XGBoost
# =========================================================

# IMPORTANT:
# Because SMOTE already balances the training set,
# we do NOT use the huge scale_pos_weight here.

model = XGBClassifier(
    n_estimators=250,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    eval_metric="logloss"
)


model.fit(
    X_train_smote,
    y_train_smote
)


# =========================================================
# 8. Threshold search on VALIDATION ONLY
# =========================================================

val_probabilities = (
    model.predict_proba(
        X_val_processed
    )[:, 1]
)


threshold_results = []


for threshold in np.arange(
    0.05,
    0.96,
    0.01
):

    predictions = (
        val_probabilities
        >= threshold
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


best_row = threshold_df.loc[
    threshold_df["f1"].idxmax()
]


best_threshold = float(
    best_row["threshold"]
)


print("\n" + "=" * 60)
print("VALIDATION THRESHOLD SELECTION")
print("=" * 60)

print(
    f"Best Threshold: "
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


threshold_df.to_csv(
    "results/twf_smote/"
    "twf_threshold_results.csv",
    index=False
)


# =========================================================
# 9. Final Test Evaluation
# =========================================================

test_probabilities = (
    model.predict_proba(
        X_test_processed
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


# =========================================================
# 10. Print Final Results
# =========================================================

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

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


# =========================================================
# 11. Compare against previous TWF model
# =========================================================

print("\n" + "=" * 60)
print("COMPARISON WITH PREVIOUS TWF MODEL")
print("=" * 60)


baseline_precision = 0.057143
baseline_recall = 0.200000
baseline_f1 = 0.088889
baseline_pr_auc = 0.046968


comparison_df = pd.DataFrame({
    "metric": [
        "Precision",
        "Recall",
        "F1",
        "PR-AUC"
    ],

    "Previous_TWF": [
        baseline_precision,
        baseline_recall,
        baseline_f1,
        baseline_pr_auc
    ],

    "TWF_SMOTE": [
        precision,
        recall,
        f1,
        pr_auc
    ]
})


print(
    comparison_df.to_string(
        index=False
    )
)


comparison_df.to_csv(
    "results/twf_smote/"
    "twf_comparison.csv",
    index=False
)


# =========================================================
# 12. Save model components
# =========================================================

joblib.dump(
    preprocessor,
    "model/saved_models/twf_smote/"
    "twf_preprocessor.pkl"
)


joblib.dump(
    model,
    "model/saved_models/twf_smote/"
    "twf_model.pkl"
)


joblib.dump(
    best_threshold,
    "model/saved_models/twf_smote/"
    "twf_threshold.pkl"
)


print("\nSaved files:")

print(
    "model/saved_models/twf_smote/"
)

print(
    "results/twf_smote/"
)