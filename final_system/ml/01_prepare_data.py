from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTENC


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

# Project root: FYP-Phase2/
BASE_DIR = Path(__file__).resolve().parents[2]

# Original AI4I dataset
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"

# Output directory
OUTPUT_DIR = BASE_DIR / "final_system" / "data"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# Features used by the multiclass model
FEATURE_COLS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


# AI4I failure types
FAILURE_TYPES = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


# ============================================================
# 1. LOAD ORIGINAL DATA
# ============================================================

print("=" * 80)
print("FINAL SYSTEM - DATA PREPARATION")
print("=" * 80)

df = pd.read_csv(DATA_PATH)

print(
    f"\nOriginal AI4I records: "
    f"{len(df)}"
)


# ============================================================
# 2. SELECT SINGLE-FAILURE RECORDS
# ============================================================

# Count how many failure flags are active in each record.
df["FailureCount"] = (
    df[FAILURE_TYPES]
    .sum(axis=1)
)

# Stage 2 multiclass diagnosis is trained only on records
# containing exactly one failure type.
single_failure_df = df[
    df["FailureCount"] == 1
].copy()


# Convert the five binary failure columns into one
# multiclass target column.
single_failure_df["FailureType"] = (
    single_failure_df[FAILURE_TYPES]
    .idxmax(axis=1)
)


print(
    f"Single-failure records: "
    f"{len(single_failure_df)}"
)

print("\nOriginal failure distribution:")

print(
    single_failure_df["FailureType"]
    .value_counts()
    .reindex(FAILURE_TYPES)
)


# ============================================================
# 3. KEEP ONLY MODEL INPUTS + TARGET
# ============================================================

model_df = single_failure_df[
    FEATURE_COLS + ["FailureType"]
].copy()


# ============================================================
# 4. SPLIT ORIGINAL DATA BEFORE AUGMENTATION
# ============================================================

# IMPORTANT:
# The original real data is split BEFORE applying SMOTENC.
#
# 75% -> real training data
# 25% -> real evaluation data
#
# This prevents synthetic samples from entering the
# evaluation set.

train_df, evaluation_df = train_test_split(
    model_df,
    test_size=0.25,
    stratify=model_df["FailureType"],
    random_state=RANDOM_STATE,
)


train_df = train_df.reset_index(
    drop=True
)

evaluation_df = evaluation_df.reset_index(
    drop=True
)


print("\n" + "=" * 80)
print("REAL DATA SPLIT")
print("=" * 80)

print(
    f"\nReal training records: "
    f"{len(train_df)}"
)

print(
    f"Real evaluation records: "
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
# 5. PREPARE DATA FOR SMOTENC
# ============================================================

X_train = train_df[
    FEATURE_COLS
].copy()

y_train = train_df[
    "FailureType"
].copy()


# ============================================================
# 6. APPLY SMOTENC TO TRAINING DATA ONLY
# ============================================================

# Create exactly 1,000 training records for each
# failure type.
#
# 5 failure types x 1,000 = 5,000 training records.

sampling_strategy = {
    failure_type: 1000
    for failure_type in FAILURE_TYPES
}


# "Type" is a categorical feature:
#
# L = Low quality variant
# M = Medium quality variant
# H = High quality variant
#
# We keep it as a categorical value instead of manually
# converting it into arbitrary numeric IDs.

smotenc = SMOTENC(
    categorical_features=["Type"],
    sampling_strategy=sampling_strategy,
    random_state=RANDOM_STATE,
)


X_resampled, y_resampled = smotenc.fit_resample(
    X_train,
    y_train,
)


# ============================================================
# 7. BUILD BALANCED TRAINING DATASET
# ============================================================

# Depending on the imbalanced-learn version,
# X_resampled may already be a DataFrame.
# Creating a DataFrame here guarantees consistent columns.

balanced_train_df = pd.DataFrame(
    X_resampled,
    columns=FEATURE_COLS,
)


balanced_train_df["FailureType"] = (
    pd.Series(y_resampled)
    .reset_index(drop=True)
)


balanced_train_df = balanced_train_df.reset_index(
    drop=True
)


print("\n" + "=" * 80)
print("SMOTENC BALANCED TRAINING DATA")
print("=" * 80)


print(
    f"\nBalanced training records: "
    f"{len(balanced_train_df)}"
)


print("\nBalanced distribution:")

print(
    balanced_train_df["FailureType"]
    .value_counts()
    .reindex(FAILURE_TYPES)
)


# ============================================================
# 8. VALIDATION CHECKS
# ============================================================

print("\n" + "=" * 80)
print("VALIDATION CHECKS")
print("=" * 80)


# Check expected dataset sizes.
assert len(train_df) == 243, (
    "Unexpected real training size."
)

assert len(evaluation_df) == 81, (
    "Unexpected evaluation size."
)

assert len(balanced_train_df) == 5000, (
    "Unexpected balanced training size."
)


# Check that every failure class has exactly 1,000 records.
balanced_counts = (
    balanced_train_df["FailureType"]
    .value_counts()
)

for failure_type in FAILURE_TYPES:

    assert balanced_counts[
        failure_type
    ] == 1000, (
        f"{failure_type} does not have "
        "exactly 1,000 records."
    )


# Check that Type still contains valid categorical values.
valid_types = {
    "L",
    "M",
    "H",
}

generated_types = set(
    balanced_train_df["Type"]
    .dropna()
    .unique()
)

assert generated_types.issubset(
    valid_types
), (
    "Unexpected values found in Type."
)


print("\n✓ Real training size is correct.")
print("✓ Real evaluation size is correct.")
print("✓ Balanced training size is correct.")
print("✓ Every failure type has 1,000 records.")
print("✓ Product Type remains categorical (L/M/H).")


# ============================================================
# 9. SAVE DATASETS
# ============================================================

real_train_path = (
    OUTPUT_DIR
    / "real_train.csv"
)

evaluation_path = (
    OUTPUT_DIR
    / "real_evaluation.csv"
)

balanced_path = (
    OUTPUT_DIR
    / "balanced_train_5000.csv"
)


train_df.to_csv(
    real_train_path,
    index=False,
)

evaluation_df.to_csv(
    evaluation_path,
    index=False,
)

balanced_train_df.to_csv(
    balanced_path,
    index=False,
)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("DATA PREPARATION COMPLETE")
print("=" * 80)


print("\nSaved files:")

print(
    f"1. {real_train_path}"
)

print(
    f"2. {evaluation_path}"
)

print(
    f"3. {balanced_path}"
)


print("\nMethodology:")

print(
    "- Started from the original AI4I dataset."
)

print(
    "- Selected records containing exactly one failure type."
)

print(
    "- Split original records BEFORE augmentation."
)

print(
    "- Evaluation data contains original records only."
)

print(
    "- SMOTENC was applied ONLY to the training data."
)

print(
    "- Product Type was handled as a categorical feature."
)

print(
    "- Balanced training data contains "
    "1,000 records per failure type."
)

print(
    "- Total balanced training records: 5,000."
)