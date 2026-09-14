from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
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

DATA_PATH = (
    BASE_DIR
    / "data"
    / "ai4i2020.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "clean_failure_augmentation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "clean_failure_augmentation_results.csv"
)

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

CATEGORICAL_FEATURES = [
    "Type",
]


TARGETS = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


# We are testing moderate augmentation,
# not thousands of duplicated copies immediately.
TARGET_POSITIVE_COUNTS = [
    500,
    1000,
]


# Primary operational constraint:
# at most 1% false positive rate on validation.
MAX_VALIDATION_FPR = 0.01


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 100)
print("CLEAN FAILURE-TYPE AUGMENTATION EXPERIMENT")
print("=" * 100)

print(f"Dataset rows: {len(df)}")

for target in TARGETS:
    print(
        f"{target}: "
        f"{int(df[target].sum())} positives"
    )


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
print("=" * 100)
print("ORIGINAL DATA SPLIT")
print("=" * 100)

print(f"Train      : {len(train_df)}")
print(f"Validation : {len(val_df)}")
print(f"Test       : {len(test_df)}")


for target in TARGETS:

    print(
        f"{target:<4} | "
        f"Train={int(train_df[target].sum()):>3} | "
        f"Val={int(val_df[target].sum()):>3} | "
        f"Test={int(test_df[target].sum()):>3}"
    )


# ============================================================
# PREPROCESSOR FOR FINAL MODEL
# ============================================================

def build_preprocessor():

    return ColumnTransformer(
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
# PREPARE DATA FOR SMOTENC
#
# SMOTENC needs the categorical feature represented by a
# discrete value.
# We temporarily encode:
#
# L -> 0
# M -> 1
# H -> 2
#
# SMOTENC knows column 0 is categorical.
# After augmentation we convert it back to L/M/H.
# ============================================================

TYPE_TO_CODE = {
    "L": 0,
    "M": 1,
    "H": 2,
}

CODE_TO_TYPE = {
    0: "L",
    1: "M",
    2: "H",
}


def prepare_for_smotenc(X):

    result = X.copy()

    result["Type"] = (
        result["Type"]
        .map(TYPE_TO_CODE)
        .astype(int)
    )

    # Put Type first because categorical_features=[0]
    return result[
        [
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ]
    ]


def restore_after_smotenc(X):

    result = pd.DataFrame(
        X,
        columns=[
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ],
    )

    # SMOTENC should keep valid categorical values,
    # but rounding adds an additional safety step.
    result["Type"] = (
        result["Type"]
        .round()
        .astype(int)
        .clip(0, 2)
        .map(CODE_TO_TYPE)
    )

    return result[FEATURES]


# ============================================================
# AUGMENT TRAINING SET ONLY
# ============================================================

def augment_training_data(
    train_data,
    target,
    desired_positive_count,
):

    X_original = (
        train_data[FEATURES]
        .copy()
        .reset_index(drop=True)
    )

    y_original = (
        train_data[target]
        .astype(int)
        .copy()
        .reset_index(drop=True)
    )

    original_positive_count = int(
        y_original.sum()
    )

    negative_count = int(
        (y_original == 0).sum()
    )


    print(
        f"Original positives = "
        f"{original_positive_count}"
    )

    print(
        f"Original negatives = "
        f"{negative_count}"
    )


    if desired_positive_count is None:

        print(
            "No augmentation - original training data."
        )

        return (
            X_original,
            y_original,
            original_positive_count,
            0,
        )


    if desired_positive_count <= original_positive_count:

        print(
            "Requested positive count is not larger "
            "than original count."
        )

        return (
            X_original,
            y_original,
            original_positive_count,
            0,
        )


    # SMOTENC cannot request more minority samples
    # than the majority count using this setup.
    desired_positive_count = min(
        desired_positive_count,
        negative_count - 1,
    )


    X_encoded = prepare_for_smotenc(
        X_original
    )


    smotenc = SMOTENC(
        categorical_features=[0],
        sampling_strategy={
            1: desired_positive_count
        },
        random_state=RANDOM_STATE,
        k_neighbors=5,
    )


    X_resampled, y_resampled = (
        smotenc.fit_resample(
            X_encoded,
            y_original,
        )
    )


    X_resampled = (
        restore_after_smotenc(
            X_resampled
        )
    )

    y_resampled = pd.Series(
        y_resampled
    ).astype(int)


    final_positive_count = int(
        y_resampled.sum()
    )

    synthetic_added = (
        final_positive_count
        - original_positive_count
    )


    print(
        f"Final positives    = "
        f"{final_positive_count}"
    )

    print(
        f"Synthetic added    = "
        f"{synthetic_added}"
    )

    print(
        f"Final train rows   = "
        f"{len(y_resampled)}"
    )

    print(
        f"Positive ratio     = "
        f"{y_resampled.mean() * 100:.2f}%"
    )


    return (
        X_resampled,
        y_resampled,
        final_positive_count,
        synthetic_added,
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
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
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "fpr": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# THRESHOLD SELECTION
#
# IMPORTANT:
#
# We do NOT simply choose the threshold with highest F1.
#
# Primary rule:
#
# Validation False Positive Rate <= 1%
#
# Among eligible thresholds:
# 1. Highest Recall
# 2. Highest F1
# 3. Highest Precision
# 4. Fewer FP
#
# ============================================================

def select_threshold(
    y_true,
    probabilities,
):

    threshold_results = []


    # Use a detailed threshold grid.
    for threshold in np.arange(
        0.01,
        1.00,
        0.01,
    ):

        metrics = calculate_metrics(
            y_true,
            probabilities,
            threshold,
        )

        threshold_results.append(
            {
                "threshold":
                    round(
                        float(threshold),
                        2,
                    ),

                **metrics,
            }
        )


    threshold_df = pd.DataFrame(
        threshold_results
    )


    eligible = threshold_df[
        threshold_df["fpr"]
        <= MAX_VALIDATION_FPR
    ].copy()


    # We prefer thresholds that detect at least
    # one real positive.
    eligible_with_tp = eligible[
        eligible["tp"] > 0
    ].copy()


    if len(eligible_with_tp) > 0:

        eligible = (
            eligible_with_tp
        )

        selection_rule = (
            "FPR <= 1% + detected positives"
        )


    elif len(eligible) > 0:

        selection_rule = (
            "FPR <= 1%, but no threshold detected "
            "a validation positive"
        )


    else:

        # Extremely unlikely fallback.
        eligible = threshold_df.copy()

        selection_rule = (
            "No threshold satisfied FPR <= 1%; "
            "fallback used"
        )


    best = eligible.sort_values(
        by=[
            "recall",
            "f1",
            "precision",
            "fp",
            "threshold",
        ],
        ascending=[
            False,
            False,
            False,
            True,
            False,
        ],
    ).iloc[0]


    return (
        float(
            best["threshold"]
        ),
        selection_rule,
        threshold_df,
    )


# ============================================================
# MODEL
# ============================================================

def build_model():

    return Pipeline(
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


# ============================================================
# RUN EXPERIMENT
# ============================================================

all_results = []


for target in TARGETS:

    print()
    print("=" * 100)
    print(f"TARGET: {target}")
    print("=" * 100)


    X_val = (
        val_df[FEATURES]
        .copy()
    )

    y_val = (
        val_df[target]
        .astype(int)
        .copy()
    )


    X_test = (
        test_df[FEATURES]
        .copy()
    )

    y_test = (
        test_df[target]
        .astype(int)
        .copy()
    )


    experiments = [
        {
            "name": "Original",
            "positive_count": None,
        },
        {
            "name": "SMOTENC to 500",
            "positive_count": 500,
        },
        {
            "name": "SMOTENC to 1000",
            "positive_count": 1000,
        },
    ]


    for experiment in experiments:

        print()
        print("-" * 100)

        print(
            f"{target} | "
            f"{experiment['name']}"
        )

        print("-" * 100)


        (
            X_train,
            y_train,
            final_positive_count,
            synthetic_added,
        ) = augment_training_data(
            train_df,
            target,
            experiment[
                "positive_count"
            ],
        )


        model = build_model()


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


        (
            threshold,
            threshold_rule,
            threshold_df,
        ) = select_threshold(
            y_val,
            val_probabilities,
        )


        val_metrics = calculate_metrics(
            y_val,
            val_probabilities,
            threshold,
        )


        test_metrics = calculate_metrics(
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
            f"Selection rule      : "
            f"{threshold_rule}"
        )

        print()

        print(
            "Validation -> "
            f"P={val_metrics['precision']:.4f} | "
            f"R={val_metrics['recall']:.4f} | "
            f"F1={val_metrics['f1']:.4f} | "
            f"PR-AUC={val_metrics['pr_auc']:.4f} | "
            f"FPR={val_metrics['fpr']:.4f}"
        )

        print(
            "Validation CM -> "
            f"TN={val_metrics['tn']} | "
            f"FP={val_metrics['fp']} | "
            f"FN={val_metrics['fn']} | "
            f"TP={val_metrics['tp']}"
        )


        print()

        print(
            "Test       -> "
            f"P={test_metrics['precision']:.4f} | "
            f"R={test_metrics['recall']:.4f} | "
            f"F1={test_metrics['f1']:.4f} | "
            f"ROC-AUC={test_metrics['roc_auc']:.4f} | "
            f"PR-AUC={test_metrics['pr_auc']:.4f} | "
            f"FPR={test_metrics['fpr']:.4f}"
        )

        print(
            "Test CM    -> "
            f"TN={test_metrics['tn']} | "
            f"FP={test_metrics['fp']} | "
            f"FN={test_metrics['fn']} | "
            f"TP={test_metrics['tp']}"
        )


        all_results.append(
            {
                "target":
                    target,

                "method":
                    experiment["name"],

                "original_train_positives":
                    int(
                        train_df[target].sum()
                    ),

                "final_train_positives":
                    final_positive_count,

                "synthetic_added":
                    synthetic_added,

                "threshold":
                    threshold,

                "threshold_rule":
                    threshold_rule,

                "val_precision":
                    val_metrics[
                        "precision"
                    ],

                "val_recall":
                    val_metrics[
                        "recall"
                    ],

                "val_f1":
                    val_metrics[
                        "f1"
                    ],

                "val_pr_auc":
                    val_metrics[
                        "pr_auc"
                    ],

                "val_fpr":
                    val_metrics[
                        "fpr"
                    ],

                "val_fp":
                    val_metrics[
                        "fp"
                    ],

                "val_fn":
                    val_metrics[
                        "fn"
                    ],

                "val_tp":
                    val_metrics[
                        "tp"
                    ],

                "test_precision":
                    test_metrics[
                        "precision"
                    ],

                "test_recall":
                    test_metrics[
                        "recall"
                    ],

                "test_f1":
                    test_metrics[
                        "f1"
                    ],

                "test_roc_auc":
                    test_metrics[
                        "roc_auc"
                    ],

                "test_pr_auc":
                    test_metrics[
                        "pr_auc"
                    ],

                "test_fpr":
                    test_metrics[
                        "fpr"
                    ],

                "test_fp":
                    test_metrics[
                        "fp"
                    ],

                "test_fn":
                    test_metrics[
                        "fn"
                    ],

                "test_tp":
                    test_metrics[
                        "tp"
                    ],
            }
        )


# ============================================================
# RESULTS
# ============================================================

results_df = pd.DataFrame(
    all_results
)


print()
print("=" * 100)
print("FINAL CLEAN AUGMENTATION RESULTS")
print("=" * 100)


display_columns = [
    "target",
    "method",

    "original_train_positives",
    "final_train_positives",
    "synthetic_added",

    "threshold",

    "val_precision",
    "val_recall",
    "val_f1",
    "val_fpr",
    "val_fp",
    "val_tp",

    "test_precision",
    "test_recall",
    "test_f1",
    "test_pr_auc",
    "test_fpr",
    "test_fp",
    "test_fn",
    "test_tp",
]


print(
    results_df[
        display_columns
    ].to_string(
        index=False
    )
)


# ============================================================
# RANK BY VALIDATION ONLY
# ============================================================

print()
print("=" * 100)
print("BEST METHOD PER TARGET - BASED ON VALIDATION ONLY")
print("=" * 100)


for target in TARGETS:

    target_results = (
        results_df[
            results_df["target"]
            == target
        ]
        .sort_values(
            by=[
                "val_recall",
                "val_f1",
                "val_precision",
                "val_fp",
            ],
            ascending=[
                False,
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
                "threshold",

                "val_precision",
                "val_recall",
                "val_f1",
                "val_fpr",
                "val_fp",
                "val_tp",

                "test_precision",
                "test_recall",
                "test_f1",
                "test_fpr",
                "test_fp",
                "test_tp",
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUTPUT_PATH,
    index=False,
)


print()
print("=" * 100)
print("EXPERIMENT COMPLETED")
print("=" * 100)

print(
    f"Results saved to:\n"
    f"{OUTPUT_PATH}"
)