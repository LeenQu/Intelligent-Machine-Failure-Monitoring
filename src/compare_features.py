import pandas as pd
import numpy as np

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


# -----------------------------------
# 1. Load dataset
# -----------------------------------

df = pd.read_csv("data/ai4i2020.csv")


# Rename columns to simpler names
# This also avoids problems with [ ] in XGBoost feature names
df = df.rename(columns={
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure"
})


# -----------------------------------
# 2. Define features
# -----------------------------------

NUMERICAL_FEATURES = [
    "air_temp",
    "process_temp",
    "rpm",
    "torque",
    "tool_wear"
]

TARGET = "machine_failure"


# Model A
features_A = NUMERICAL_FEATURES

# Model B
features_B = NUMERICAL_FEATURES + ["Type"]

y = df[TARGET]


# -----------------------------------
# 3. Same train/test split for BOTH
# -----------------------------------

train_indices, test_indices = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=42,
    stratify=y
)

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]


# -----------------------------------
# 4. Handle class imbalance
# -----------------------------------

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("Scale Pos Weight:", scale_pos_weight)


# -----------------------------------
# Evaluation function
# -----------------------------------

def evaluate_model(name, model, X_train, X_test):

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)
    pr_auc = average_precision_score(y_test, probabilities)

    cm = confusion_matrix(y_test, predictions)

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    return {
        "name": name,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    }


# -----------------------------------
# 5. MODEL A
# 5 numerical features only
# -----------------------------------

X_A = df[features_A]

X_A_train = X_A.iloc[train_indices]
X_A_test = X_A.iloc[test_indices]


model_A = XGBClassifier(
    n_estimators=250,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric="logloss"
)


results_A = evaluate_model(
    "MODEL A - 5 Numerical Features",
    model_A,
    X_A_train,
    X_A_test
)


# -----------------------------------
# 6. MODEL B
# 5 numerical features + Type
# -----------------------------------

X_B = df[features_B]

X_B_train = X_B.iloc[train_indices]
X_B_test = X_B.iloc[test_indices]


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            "passthrough",
            NUMERICAL_FEATURES
        ),
        (
            "product_type",
            OneHotEncoder(handle_unknown="ignore"),
            ["Type"]
        )
    ]
)


model_B = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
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
)


results_B = evaluate_model(
    "MODEL B - 5 Features + Product Type",
    model_B,
    X_B_train,
    X_B_test
)


# -----------------------------------
# 7. Final comparison
# -----------------------------------

print("\n")
print("=" * 60)
print("FINAL COMPARISON")
print("=" * 60)

print(
    f"{'Metric':<15}"
    f"{'Model A':>12}"
    f"{'Model B':>12}"
)

print("-" * 60)

for metric in [
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc"
]:

    print(
        f"{metric:<15}"
        f"{results_A[metric]:>12.4f}"
        f"{results_B[metric]:>12.4f}"
    )