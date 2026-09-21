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

DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"

OUTPUT_DIR = BASE_DIR / "final_system" / "data"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


FEATURE_COLS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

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

print(f"\nOriginal AI4I records: {len(df)}")


# ============================================================
# 2. SELECT SINGLE-FAILURE RECORDS
# ============================================================

df["FailureCount"] = df[FAILURE_TYPES].sum(axis=1)

single_failure_df = df[
    df["FailureCount"] == 1
].copy()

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
# 4. SPLIT BEFORE AUGMENTATION
# ============================================================

train_df, evaluation_df = train_test_split(
    model_df,
    test_size=0.25,
    stratify=model_df["FailureType"],
    random_state=RANDOM_STATE,
)

train_df = train_df.reset_index(drop=True)
evaluation_df = evaluation_df.reset_index(drop=True)


print("\n" + "=" * 80)
print("REAL DATA SPLIT")
print("=" * 80)

print(f"\nReal training records: {len(train_df)}")
print(f"Real evaluation records: {len(evaluation_df)}")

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

X_train = train_df[FEATURE_COLS].copy()
y_train = train_df["FailureType"].copy()

# SMOTENC needs the categorical feature represented numerically.
TYPE_TO_ID = {
    "L": 0,
    "M": 1,
    "H": 2,
}

ID_TO_TYPE = {
    0: "L",
    1: "M",
    2: "H",
}

X_train_encoded = X_train.copy()

X_train_encoded["Type"] = (
    X_train_encoded["Type"]
    .map(TYPE_TO_ID)
)


# ============================================================
# 6. SMOTENC → 5,000 BALANCED TRAINING RECORDS
# ============================================================

# 1,000 records for each of the five failure types.
sampling_strategy = {
    failure_type: 1000
    for failure_type in FAILURE_TYPES
}

smotenc = SMOTENC(
    categorical_features=[0],
    sampling_strategy=sampling_strategy,
    random_state=RANDOM_STATE,
)

X_resampled, y_resampled = smotenc.fit_resample(
    X_train_encoded,
    y_train,
)


# ============================================================
# 7. CONVERT BACK TO NORMAL FORMAT
# ============================================================

balanced_train_df = pd.DataFrame(
    X_resampled,
    columns=FEATURE_COLS,
)

balanced_train_df["Type"] = (
    balanced_train_df["Type"]
    .round()
    .astype(int)
    .map(ID_TO_TYPE)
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
# 8. SAVE DATASETS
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
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("DATA PREPARATION COMPLETE")
print("=" * 80)

print("\nSaved files:")

print(f"1. {real_train_path}")
print(f"2. {evaluation_path}")
print(f"3. {balanced_path}")

print("\nImportant:")
print("- Original AI4I data was split BEFORE augmentation.")
print("- Evaluation data contains original records only.")
print("- SMOTENC was applied ONLY to the training data.")
print("- Balanced training data contains 1,000 records per class.")