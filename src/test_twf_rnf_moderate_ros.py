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

from imblearn.over_sampling import RandomOverSampler
from xgboost import XGBClassifier


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"

RANDOM_STATE = 42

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


TARGET_CONFIG = {
    "TWF": [
        50,
        75,
        100,
        125,
    ],

    "RNF": [
        25,
        50,
        75,
        100,
        125,
    ],
}


# ============================================================
# LOAD ORIGINAL DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 90)
print("TWF / RNF MODERATE RANDOM OVERSAMPLING EXPERIMENT")
print("=" * 90)

print(f"Original rows : {len(df)}")
print(f"TWF positives : {int(df['TWF'].sum())}")
print(f"RNF positives : {int(df['RNF'].sum())}")


# ============================================================
# ORIGINAL SPLIT
# IMPORTANT:
# Oversampling happens AFTER splitting.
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
print("DATA SPLIT")
print(f"Train      : {len(train_df)}")
print(f"Validation : {len(val_df)}")
print(f"Test       : {len(test_df)}")


# ============================================================
# PREPROCESSOR
# ============================================================

def build_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "num",
                "passthrough",
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


# ============================================================
# RANDOM OVERSAMPLING TO EXACT POSITIVE COUNT
# ============================================================

def apply_ros(
    train_data,
    target,
    desired_positive_count,
):

    X = train_data[
        FEATURES
    ].copy()

    y = train_data[
        target
    ].astype(int).copy()

    original_positive_count = int(
        y.sum()
    )

    original_negative_count = int(
        (y == 0).sum()
    )

    print(
        f"Original positives : "
        f"{original_positive_count}"
    )

    print(
        f"Original negatives : "
        f"{original_negative_count}"
    )

    print(
        f"Requested positives: "
        f"{desired_positive_count}"
    )

    # No oversampling if requested count is not larger
    if (
        desired_positive_count
        <= original_positive_count
    ):

        print(
            "No oversampling required."
        )

        return X, y

    ros = RandomOverSampler(
        sampling_strategy={
            1: desired_positive_count
        },
        random_state=RANDOM_STATE,
    )

    X_resampled, y_resampled = (
        ros.fit_resample(
            X,
            y,
        )
    )

    final_positive_count = int(
        y_resampled.sum()
    )

    duplicated_rows = (
        final_positive_count
        - original_positive_count
    )

    positive_percentage = (
        y_resampled.mean()
        * 100
    )

    print(
        f"Duplicated positives added : "
        f"{duplicated_rows}"
    )

    print(
        f"Final positives            : "
        f"{final_positive_count}"
    )

    print(
        f"Final training rows        : "
        f"{len(y_resampled)}"
    )

    print(
        f"Positive percentage        : "
        f"{positive_percentage:.2f}%"
    )

    return (
        X_resampled,
        y_resampled,
    )


# ============================================================
# THRESHOLD SEARCH
# ============================================================

def find_best_threshold(
    y_true,
    probabilities,
):

    rows = []

    for threshold in np.arange(
        0.05,
        0.96,
        0.01,
    ):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()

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
                "threshold":
                    threshold,

                "precision":
                    precision,

                "recall":
                    recall,

                "f1":
                    f1,

                "tn":
                    tn,

                "fp":
                    fp,

                "fn":
                    fn,

                "tp":
                    tp,
            }
        )

    threshold_df = pd.DataFrame(
        rows
    )

    # Highest validation F1
    # Then higher recall
    # Then fewer false positives
    best = threshold_df.sort_values(
        [
            "f1",
            "recall",
            "fp",
        ],
        ascending=[
            False,
            False,
            True,
        ],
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

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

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

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    return {
        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,

        "roc_auc":
            roc_auc,

        "pr_auc":
            pr_auc,

        "fpr":
            fpr,

        "tn":
            tn,

        "fp":
            fp,

        "fn":
            fn,

        "tp":
            tp,
    }


# ============================================================
# RUN EXPERIMENTS
# ============================================================

all_results = []


for target, desired_counts in TARGET_CONFIG.items():

    print()
    print("=" * 90)
    print(f"TARGET: {target}")
    print("=" * 90)

    print(
        f"Train positives      : "
        f"{int(train_df[target].sum())}"
    )

    print(
        f"Validation positives : "
        f"{int(val_df[target].sum())}"
    )

    print(
        f"Test positives       : "
        f"{int(test_df[target].sum())}"
    )

    X_val = val_df[
        FEATURES
    ].copy()

    y_val = val_df[
        target
    ].astype(int).copy()

    X_test = test_df[
        FEATURES
    ].copy()

    y_test = test_df[
        target
    ].astype(int).copy()


    # ========================================================
    # BASELINE FIRST
    # ========================================================

    experiments = [
        {
            "name": "Original",
            "desired_positive_count": None,
        }
    ]

    for count in desired_counts:

        experiments.append(
            {
                "name":
                    f"ROS to {count}",

                "desired_positive_count":
                    count,
            }
        )


    # ========================================================
    # EXPERIMENT LOOP
    # ========================================================

    for experiment in experiments:

        print()
        print("-" * 90)

        print(
            f"METHOD: "
            f"{experiment['name']}"
        )

        print("-" * 90)

        # ----------------------------------------------------
        # ORIGINAL TRAINING SET
        # ----------------------------------------------------

        if (
            experiment[
                "desired_positive_count"
            ]
            is None
        ):

            X_train = train_df[
                FEATURES
            ].copy()

            y_train = train_df[
                target
            ].astype(int).copy()

            original_positives = int(
                y_train.sum()
            )

            final_positives = (
                original_positives
            )

            duplicates_added = 0

        # ----------------------------------------------------
        # RANDOM OVERSAMPLING
        # ----------------------------------------------------

        else:

            original_positives = int(
                train_df[
                    target
                ].sum()
            )

            (
                X_train,
                y_train,
            ) = apply_ros(
                train_df,
                target,
                experiment[
                    "desired_positive_count"
                ],
            )

            final_positives = int(
                y_train.sum()
            )

            duplicates_added = (
                final_positives
                - original_positives
            )


        # ====================================================
        # MODEL
        # ====================================================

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
                        scale_pos_weight=1.0,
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


        # ====================================================
        # PROBABILITIES
        # ====================================================

        val_prob = model.predict_proba(
            X_val
        )[:, 1]

        test_prob = model.predict_proba(
            X_test
        )[:, 1]


        # ====================================================
        # VALIDATION THRESHOLD
        # ====================================================

        best_threshold = (
            find_best_threshold(
                y_val,
                val_prob,
            )
        )

        threshold = float(
            best_threshold[
                "threshold"
            ]
        )


        # ====================================================
        # METRICS
        # ====================================================

        val_metrics = evaluate(
            y_val,
            val_prob,
            threshold,
        )

        test_metrics = evaluate(
            y_test,
            test_prob,
            threshold,
        )


        # ====================================================
        # PRINT
        # ====================================================

        print()

        print(
            f"Selected threshold : "
            f"{threshold:.2f}"
        )

        print(
            "Validation -> "
            f"P={val_metrics['precision']:.4f} | "
            f"R={val_metrics['recall']:.4f} | "
            f"F1={val_metrics['f1']:.4f} | "
            f"PR-AUC={val_metrics['pr_auc']:.4f}"
        )

        print(
            "Validation CM -> "
            f"TN={val_metrics['tn']} | "
            f"FP={val_metrics['fp']} | "
            f"FN={val_metrics['fn']} | "
            f"TP={val_metrics['tp']} | "
            f"FPR={val_metrics['fpr']:.4f}"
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
            "Test CM    -> "
            f"TN={test_metrics['tn']} | "
            f"FP={test_metrics['fp']} | "
            f"FN={test_metrics['fn']} | "
            f"TP={test_metrics['tp']} | "
            f"FPR={test_metrics['fpr']:.4f}"
        )


        # ====================================================
        # SAVE RESULT
        # ====================================================

        all_results.append(
            {
                "target":
                    target,

                "method":
                    experiment["name"],

                "original_train_positives":
                    original_positives,

                "final_train_positives":
                    final_positives,

                "duplicates_added":
                    duplicates_added,

                "threshold":
                    threshold,

                "val_precision":
                    val_metrics["precision"],

                "val_recall":
                    val_metrics["recall"],

                "val_f1":
                    val_metrics["f1"],

                "val_pr_auc":
                    val_metrics["pr_auc"],

                "val_fpr":
                    val_metrics["fpr"],

                "val_fp":
                    val_metrics["fp"],

                "val_fn":
                    val_metrics["fn"],

                "val_tp":
                    val_metrics["tp"],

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

                "test_fpr":
                    test_metrics["fpr"],

                "test_fp":
                    test_metrics["fp"],

                "test_fn":
                    test_metrics["fn"],

                "test_tp":
                    test_metrics["tp"],
            }
        )


# ============================================================
# FINAL RESULTS
# ============================================================

results_df = pd.DataFrame(
    all_results
)

print()
print("=" * 90)
print("FINAL MODERATE ROS COMPARISON")
print("=" * 90)

columns_to_show = [
    "target",
    "method",
    "original_train_positives",
    "final_train_positives",
    "duplicates_added",
    "threshold",

    "val_precision",
    "val_recall",
    "val_f1",
    "val_pr_auc",
    "val_fp",

    "test_precision",
    "test_recall",
    "test_f1",
    "test_pr_auc",
    "test_fp",
    "test_fn",
    "test_tp",
]

print(
    results_df[
        columns_to_show
    ].to_string(
        index=False
    )
)


# ============================================================
# BEST VALIDATION RESULT PER TARGET
# ============================================================

print()
print("=" * 90)
print("BEST METHODS BASED ON VALIDATION")
print("=" * 90)

for target in TARGET_CONFIG:

    target_results = (
        results_df[
            results_df["target"]
            == target
        ]
        .sort_values(
            [
                "val_f1",
                "val_recall",
                "val_fp",
            ],
            ascending=[
                False,
                False,
                True,
            ],
        )
    )

    print()
    print(f"TARGET: {target}")

    print(
        target_results[
            [
                "method",
                "val_precision",
                "val_recall",
                "val_f1",
                "val_pr_auc",
                "val_fp",
                "test_precision",
                "test_recall",
                "test_f1",
                "test_fp",
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# SAVE CSV
# ============================================================

output_dir = (
    BASE_DIR
    / "results"
    / "moderate_ros"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)

output_path = (
    output_dir
    / "twf_rnf_moderate_ros.csv"
)

results_df.to_csv(
    output_path,
    index=False,
)


print()
print("=" * 90)
print("EXPERIMENT COMPLETED")
print("=" * 90)

print(
    f"Results saved to:\n"
    f"{output_path}"
)