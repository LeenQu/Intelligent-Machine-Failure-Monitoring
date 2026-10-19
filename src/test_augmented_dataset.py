from pathlib import Path

import numpy as np
import pandas as pd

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
)

from xgboost import XGBClassifier


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

ORIGINAL_PATH = BASE_DIR / "data" / "ai4i2020.csv"
AUGMENTED_PATH = BASE_DIR / "data" / "Ai2020_augmented.csv"


# ============================================================
# LOAD DATA
# ============================================================

original_df = pd.read_csv(ORIGINAL_PATH)
augmented_df = pd.read_csv(AUGMENTED_PATH)


print("=" * 70)
print("AUGMENTED DATASET EXPERIMENT")
print("=" * 70)

print(f"Original dataset rows  : {len(original_df)}")
print(f"Augmented dataset rows : {len(augmented_df)}")


# ============================================================
# EXTRACT SYNTHETIC ROWS ONLY
# ============================================================

# First 10,000 rows are the original AI4I rows.
synthetic_df = augmented_df.iloc[len(original_df):].copy()

print(f"Synthetic rows         : {len(synthetic_df)}")


# ============================================================
# RENAME COLUMNS
# ============================================================

rename_map = {
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure",
}

original_df = original_df.rename(columns=rename_map)
synthetic_df = synthetic_df.rename(columns=rename_map)


# ============================================================
# FEATURES
# ============================================================

numeric_features = [
    "air_temp",
    "process_temp",
    "rpm",
    "torque",
    "tool_wear",
]

categorical_features = ["Type"]

feature_columns = numeric_features + categorical_features


# ============================================================
# ORIGINAL DATA SPLIT ONLY
# ============================================================

indices = np.arange(len(original_df))

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.40,
    stratify=original_df["machine_failure"],
    random_state=42,
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    stratify=original_df.loc[temp_idx, "machine_failure"],
    random_state=42,
)


train_original = original_df.iloc[train_idx].copy()
val_df = original_df.iloc[val_idx].copy()
test_df = original_df.iloc[test_idx].copy()


print()
print("ORIGINAL SPLIT")
print(f"Train      : {len(train_original)}")
print(f"Validation : {len(val_df)}")
print(f"Test       : {len(test_df)}")


# ============================================================
# ADD SYNTHETIC DATA TO TRAINING ONLY
# ============================================================

train_augmented = pd.concat(
    [
        train_original,
        synthetic_df,
    ],
    ignore_index=True,
)


print()
print("TRAINING AFTER AUGMENTATION")
print(f"Original training rows : {len(train_original)}")
print(f"Synthetic rows added   : {len(synthetic_df)}")
print(f"Final training rows    : {len(train_augmented)}")


# ============================================================
# PREPROCESSOR
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            "passthrough",
            numeric_features,
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features,
        ),
    ]
)


# ============================================================
# THRESHOLD SEARCH
# ============================================================

def find_best_threshold(y_true, probabilities):

    rows = []

    for threshold in np.arange(
        0.05,
        0.96,
        0.01,
    ):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )

        rows.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    results = pd.DataFrame(rows)

    eligible = results[
        results["recall"] >= 0.80
    ]

    if len(eligible) > 0:

        best = eligible.sort_values(
            ["f1", "recall"],
            ascending=False,
        ).iloc[0]

    else:

        best = results.sort_values(
            ["f1", "recall"],
            ascending=False,
        ).iloc[0]

    return best


# ============================================================
# EVALUATION
# ============================================================

def evaluate(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities,
    )

    pr_auc = average_precision_score(
        y_true,
        probabilities,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


# ============================================================
# TARGETS TO TEST
# ============================================================

targets = [
    "machine_failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


for target in targets:

    print()
    print("=" * 70)
    print(f"TARGET: {target}")
    print("=" * 70)

    X_train = train_augmented[feature_columns]
    y_train = train_augmented[target].astype(int)

    X_val = val_df[feature_columns]
    y_val = val_df[target].astype(int)

    X_test = test_df[feature_columns]
    y_test = test_df[target].astype(int)


    print(
        f"Train positives      : {int(y_train.sum())}"
    )

    print(
        f"Validation positives : {int(y_val.sum())}"
    )

    print(
        f"Test positives       : {int(y_test.sum())}"
    )


    # Avoid division by zero
    positives = y_train.sum()
    negatives = len(y_train) - positives

    if positives == 0:
        print("No positive training samples.")
        continue

    scale_pos_weight = (
        negatives / positives
    )


    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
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
                    eval_metric="logloss",
                ),
            ),
        ]
    )


    model.fit(
        X_train,
        y_train,
    )


    val_probabilities = model.predict_proba(
        X_val
    )[:, 1]

    test_probabilities = model.predict_proba(
        X_test
    )[:, 1]


    best = find_best_threshold(
        y_val,
        val_probabilities,
    )

    threshold = float(
        best["threshold"]
    )


    val_metrics = evaluate(
        y_val,
        val_probabilities,
        threshold,
    )

    test_metrics = evaluate(
        y_test,
        test_probabilities,
        threshold,
    )


    print()
    print(
        f"Selected threshold : {threshold:.2f}"
    )

    print(
        f"Validation -> "
        f"P={val_metrics['precision']:.4f} | "
        f"R={val_metrics['recall']:.4f} | "
        f"F1={val_metrics['f1']:.4f}"
    )

    print(
        f"Test       -> "
        f"P={test_metrics['precision']:.4f} | "
        f"R={test_metrics['recall']:.4f} | "
        f"F1={test_metrics['f1']:.4f} | "
        f"ROC-AUC={test_metrics['roc_auc']:.4f} | "
        f"PR-AUC={test_metrics['pr_auc']:.4f}"
    )

    print(
        f"CM         -> "
        f"TN={test_metrics['tn']} | "
        f"FP={test_metrics['fp']} | "
        f"FN={test_metrics['fn']} | "
        f"TP={test_metrics['tp']}"
    )


print()
print("=" * 70)
print("AUGMENTED DATASET EXPERIMENT COMPLETED")
print("=" * 70)