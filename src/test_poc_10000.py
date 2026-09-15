from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "Ai2020_10000.csv"

RESULT_DIR = BASE_DIR / "results" / "poc_multiclass"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

FAILURE_TYPES = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

CATEGORICAL_FEATURES = ["Type"]

TARGET = "FailureType"


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 80)
print("POC MULTICLASS TEST - 10,000 RECORD DATASET")
print("=" * 80)

print(f"\nDataset shape: {df.shape}")
print(f"Total records: {len(df)}")


# ============================================================
# CHECK CLASS BALANCE
# ============================================================

class_counts = (
    df[TARGET]
    .value_counts()
    .reindex(FAILURE_TYPES)
)

print("\nRecords per failure type:")
print(class_counts)


# Verify that dataset is exactly balanced

expected_per_class = 2000

for failure_type in FAILURE_TYPES:
    count = class_counts[failure_type]

    if count != expected_per_class:
        raise ValueError(
            f"{failure_type} has {count} records. "
            f"Expected {expected_per_class}."
        )

print("\nBalance check passed:")
print("Each failure type has exactly 2,000 records.")


# ============================================================
# FEATURES AND TARGET
# ============================================================

X = df[FEATURES].copy()
y = df[TARGET].copy()


# ============================================================
# STRATIFIED TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y,
)


print("\n" + "=" * 80)
print("TRAIN / TEST SPLIT")
print("=" * 80)

print(f"\nTraining records: {len(X_train)}")
print(f"Testing records : {len(X_test)}")

print("\nTraining class counts:")
print(
    y_train
    .value_counts()
    .reindex(FAILURE_TYPES)
)

print("\nTesting class counts:")
print(
    y_test
    .value_counts()
    .reindex(FAILURE_TYPES)
)


# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            "passthrough",
            NUMERIC_FEATURES,
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            CATEGORICAL_FEATURES,
        ),
    ]
)


# ============================================================
# RANDOM FOREST
# ============================================================

classifier = RandomForestClassifier(
    n_estimators=300,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)


model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ]
)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\n" + "=" * 80)
print("TRAINING RANDOM FOREST")
print("=" * 80)

model.fit(X_train, y_train)

print("\nTraining completed successfully.")


# ============================================================
# PREDICTION
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# OVERALL METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred,
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
)


print("\n" + "=" * 80)
print("10,000 DATASET TEST RESULTS")
print("=" * 80)

print(f"\nAccuracy    : {accuracy:.4f}")
print(f"Macro F1    : {macro_f1:.4f}")
print(f"Weighted F1 : {weighted_f1:.4f}")


# ============================================================
# PER-CLASS RESULTS
# ============================================================

print("\n" + "=" * 80)
print("PER-CLASS RESULTS")
print("=" * 80)

report_text = classification_report(
    y_test,
    y_pred,
    labels=FAILURE_TYPES,
    digits=4,
    zero_division=0,
)

print("\n" + report_text)


report_dict = classification_report(
    y_test,
    y_pred,
    labels=FAILURE_TYPES,
    output_dict=True,
    zero_division=0,
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=FAILURE_TYPES,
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


print("\n" + "=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)

print("\n", cm_df)


# ============================================================
# SAVE OVERALL RESULTS
# ============================================================

summary_df = pd.DataFrame(
    [
        {
            "dataset_size": 10000,
            "records_per_class": 2000,
            "train_records": len(X_train),
            "test_records": len(X_test),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        }
    ]
)


summary_path = (
    RESULT_DIR
    / "poc_10000_overall_results.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
)


# ============================================================
# SAVE PER-CLASS RESULTS
# ============================================================

per_class_rows = []

for failure_type in FAILURE_TYPES:

    result = report_dict[failure_type]

    per_class_rows.append(
        {
            "failure_type": failure_type,
            "precision": result["precision"],
            "recall": result["recall"],
            "f1_score": result["f1-score"],
            "support": int(result["support"]),
        }
    )


per_class_df = pd.DataFrame(per_class_rows)

per_class_path = (
    RESULT_DIR
    / "poc_10000_per_class_results.csv"
)

per_class_df.to_csv(
    per_class_path,
    index=False,
)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

cm_path = (
    RESULT_DIR
    / "poc_10000_confusion_matrix.csv"
)

cm_df.to_csv(cm_path)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 80)
print("FILES SAVED")
print("=" * 80)

print("\nOverall results:")
print(summary_path)

print("\nPer-class results:")
print(per_class_path)

print("\nConfusion matrix:")
print(cm_path)

print("\n10,000-record POC experiment completed successfully.")