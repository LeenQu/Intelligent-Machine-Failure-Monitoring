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

from imblearn.over_sampling import SMOTENC
from xgboost import XGBClassifier


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"

TARGET = "TWF"

# نجرب بدون augmentation + 30% + 60%
TARGET_RATIOS = [
    0.0,
    0.30,
    0.60,
]

RANDOM_STATE = 42


# ============================================================
# LOAD ORIGINAL DATA ONLY
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 75)
print("CLEAN TWF AUGMENTATION EXPERIMENT")
print("=" * 75)

print(f"Original rows: {len(df)}")
print(f"Original TWF positives: {int(df[TARGET].sum())}")


# ============================================================
# FEATURES
# ============================================================

feature_columns = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

numeric_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

categorical_features = ["Type"]


# ============================================================
# SPLIT ORIGINAL DATA FIRST
# ============================================================

indices = np.arange(len(df))

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.40,
    stratify=df["Machine failure"],
    random_state=RANDOM_STATE,
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    stratify=df.loc[temp_idx, "Machine failure"],
    random_state=RANDOM_STATE,
)

train_df = df.iloc[train_idx].copy()
val_df = df.iloc[val_idx].copy()
test_df = df.iloc[test_idx].copy()


print()
print("ORIGINAL SPLIT")
print(f"Train      : {len(train_df)}")
print(f"Validation : {len(val_df)}")
print(f"Test       : {len(test_df)}")

print()
print("TWF POSITIVES")
print(f"Train      : {int(train_df[TARGET].sum())}")
print(f"Validation : {int(val_df[TARGET].sum())}")
print(f"Test       : {int(test_df[TARGET].sum())}")


# ============================================================
# PREPROCESSOR
# ============================================================

def build_preprocessor():

    return ColumnTransformer(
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
# AUGMENTATION
# ============================================================

def augment_training(train_data, target_ratio):

    X = train_data[feature_columns].copy()
    y = train_data[TARGET].copy()

    # ratio 0 = baseline without augmentation
    if target_ratio == 0:

        print("\nNo augmentation used.")

        return X, y


    positives = int(y.sum())
    negatives = int((y == 0).sum())

    # target_ratio means:
    # positive / total_after_augmentation = target_ratio

    desired_positive_count = int(
        np.ceil(
            (target_ratio * negatives)
            / (1 - target_ratio)
        )
    )


    print()
    print(
        f"Original positives : {positives}"
    )

    print(
        f"Original negatives : {negatives}"
    )

    print(
        f"Desired positives  : {desired_positive_count}"
    )


    if desired_positive_count <= positives:

        print(
            "Target ratio already satisfied."
        )

        return X, y


    # Type is column index 0 in X
    categorical_indices = [0]


    smote = SMOTENC(
        categorical_features=categorical_indices,
        sampling_strategy={
            1: desired_positive_count
        },
        random_state=RANDOM_STATE,
        k_neighbors=min(
            5,
            positives - 1
        ),
    )


    X_resampled, y_resampled = (
        smote.fit_resample(
            X,
            y,
        )
    )


    print(
        f"After augmentation positives : "
        f"{int(y_resampled.sum())}"
    )

    print(
        f"After augmentation total     : "
        f"{len(y_resampled)}"
    )

    print(
        f"Minority percentage           : "
        f"{(y_resampled.mean() * 100):.2f}%"
    )


    return (
        X_resampled,
        y_resampled,
    )


# ============================================================
# THRESHOLD SELECTION
# ============================================================

def find_best_threshold(
    y_true,
    probabilities,
):

    results = []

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


        results.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )


    results_df = pd.DataFrame(
        results
    )


    best = results_df.sort_values(
        [
            "f1",
            "recall",
        ],
        ascending=False,
    ).iloc[0]


    return best


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    y_true,
    probabilities,
    threshold,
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
# RUN EXPERIMENT
# ============================================================

all_results = []


for ratio in TARGET_RATIOS:

    print()
    print("=" * 75)

    if ratio == 0:

        experiment_name = "Baseline"

    else:

        experiment_name = (
            f"SMOTENC {int(ratio * 100)}%"
        )


    print(
        f"EXPERIMENT: {experiment_name}"
    )

    print("=" * 75)


    X_train, y_train = augment_training(
        train_df,
        ratio,
    )


    X_val = val_df[
        feature_columns
    ]

    y_val = val_df[
        TARGET
    ].astype(int)


    X_test = test_df[
        feature_columns
    ]

    y_test = test_df[
        TARGET
    ].astype(int)


    model = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                ),
            ),
        ]
    )


    model.fit(
        X_train,
        y_train,
    )


    val_probabilities = (
        model.predict_proba(
            X_val
        )[:, 1]
    )


    test_probabilities = (
        model.predict_proba(
            X_test
        )[:, 1]
    )


    best_threshold = (
        find_best_threshold(
            y_val,
            val_probabilities,
        )
    )


    threshold = float(
        best_threshold[
            "threshold"
        ]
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
        f"Selected threshold : "
        f"{threshold:.2f}"
    )

    print(
        "Validation -> "
        f"P={val_metrics['precision']:.4f} | "
        f"R={val_metrics['recall']:.4f} | "
        f"F1={val_metrics['f1']:.4f}"
    )

    print(
        "Test       -> "
        f"P={test_metrics['precision']:.4f} | "
        f"R={test_metrics['recall']:.4f} | "
        f"F1={test_metrics['f1']:.4f} | "
        f"ROC-AUC={test_metrics['roc_auc']:.4f} | "
        f"PR-AUC={test_metrics['pr_auc']:.4f}"
    )

    print(
        "CM         -> "
        f"TN={test_metrics['tn']} | "
        f"FP={test_metrics['fp']} | "
        f"FN={test_metrics['fn']} | "
        f"TP={test_metrics['tp']}"
    )


    all_results.append(
        {
            "experiment": experiment_name,
            "target_ratio": ratio,
            "threshold": threshold,

            "val_precision":
                val_metrics["precision"],

            "val_recall":
                val_metrics["recall"],

            "val_f1":
                val_metrics["f1"],

            "test_precision":
                test_metrics["precision"],

            "test_recall":
                test_metrics["recall"],

            "test_f1":
                test_metrics["f1"],

            "test_roc_auc":
                test_metrics["roc_auc"],

            "test_pr_auc":
                test_metrics["pr_auc"],

            "tn":
                test_metrics["tn"],

            "fp":
                test_metrics["fp"],

            "fn":
                test_metrics["fn"],

            "tp":
                test_metrics["tp"],
        }
    )


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    all_results
)


output_dir = (
    BASE_DIR
    / "results"
    / "clean_augmentation"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)


output_path = (
    output_dir
    / "twf_clean_augmentation.csv"
)


results_df.to_csv(
    output_path,
    index=False,
)


print()
print("=" * 75)
print("FINAL COMPARISON")
print("=" * 75)

print(
    results_df.to_string(
        index=False
    )
)

print()
print(
    f"Results saved to:\n"
    f"{output_path}"
)

print()
print(
    "Experiment completed successfully."
)