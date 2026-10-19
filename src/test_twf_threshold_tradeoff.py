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
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)

from imblearn.over_sampling import SMOTENC
from xgboost import XGBClassifier


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"

OUTPUT_DIR = BASE_DIR / "results" / "twf_threshold_tradeoff"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "twf_threshold_tradeoff.csv"

RANDOM_STATE = 42

TARGET = "TWF"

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

TARGET_POSITIVE_COUNTS = [
    None,   # Original
    500,
    1000,
]

FPR_CAPS = [
    0.005,   # 0.5%
    0.010,   # 1.0%
    0.015,   # 1.5%
    0.020,   # 2.0%
    0.025,   # 2.5%
    0.030,   # 3.0%
]


# ============================================================
# LOAD + SPLIT
# ============================================================

df = pd.read_csv(DATA_PATH)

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


print("=" * 100)
print("TWF THRESHOLD / FALSE-ALARM TRADEOFF")
print("=" * 100)

print(f"Train rows      : {len(train_df)}")
print(f"Validation rows : {len(val_df)}")
print(f"Test rows       : {len(test_df)}")

print(
    f"TWF positives -> "
    f"Train={int(train_df[TARGET].sum())} | "
    f"Val={int(val_df[TARGET].sum())} | "
    f"Test={int(test_df[TARGET].sum())}"
)


# ============================================================
# PREPROCESSING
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
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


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

    result["Type"] = (
        result["Type"]
        .round()
        .astype(int)
        .clip(0, 2)
        .map(CODE_TO_TYPE)
    )

    return result[FEATURES]


# ============================================================
# AUGMENT TRAINING ONLY
# ============================================================

def augment_training(desired_positive_count):

    X_original = (
        train_df[FEATURES]
        .copy()
        .reset_index(drop=True)
    )

    y_original = (
        train_df[TARGET]
        .astype(int)
        .reset_index(drop=True)
    )

    original_positive_count = int(y_original.sum())

    if desired_positive_count is None:
        return (
            X_original,
            y_original,
            original_positive_count,
            0,
        )

    X_encoded = prepare_for_smotenc(X_original)

    smotenc = SMOTENC(
        categorical_features=[0],
        sampling_strategy={
            1: desired_positive_count
        },
        random_state=RANDOM_STATE,
        k_neighbors=5,
    )

    X_resampled, y_resampled = smotenc.fit_resample(
        X_encoded,
        y_original,
    )

    X_resampled = restore_after_smotenc(X_resampled)
    y_resampled = pd.Series(y_resampled).astype(int)

    final_positive_count = int(y_resampled.sum())

    synthetic_added = (
        final_positive_count
        - original_positive_count
    )

    return (
        X_resampled,
        y_resampled,
        final_positive_count,
        synthetic_added,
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

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# SELECT THRESHOLD UNDER FPR CAP
# ============================================================

def select_threshold_under_cap(
    y_true,
    probabilities,
    fpr_cap,
):

    candidates = []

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

        if metrics["fpr"] <= fpr_cap:

            candidates.append(
                {
                    "threshold":
                        round(
                            float(threshold),
                            2,
                        ),
                    **metrics,
                }
            )


    if len(candidates) == 0:
        return None


    candidates_df = pd.DataFrame(
        candidates
    )


    # Prefer:
    # 1. highest recall
    # 2. highest F1
    # 3. highest precision
    # 4. fewer FP
    # 5. higher threshold

    best = candidates_df.sort_values(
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


    return best.to_dict()


# ============================================================
# RUN
# ============================================================

X_val = val_df[FEATURES].copy()
y_val = val_df[TARGET].astype(int).copy()

X_test = test_df[FEATURES].copy()
y_test = test_df[TARGET].astype(int).copy()

all_results = []


for target_count in TARGET_POSITIVE_COUNTS:

    method_name = (
        "Original"
        if target_count is None
        else f"SMOTENC to {target_count}"
    )

    print()
    print("=" * 100)
    print(method_name)
    print("=" * 100)

    (
        X_train,
        y_train,
        final_positive_count,
        synthetic_added,
    ) = augment_training(
        target_count
    )


    print(
        f"Final train positives = "
        f"{final_positive_count}"
    )

    print(
        f"Synthetic added = "
        f"{synthetic_added}"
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


    val_pr_auc = average_precision_score(
        y_val,
        val_probabilities,
    )

    test_pr_auc = average_precision_score(
        y_test,
        test_probabilities,
    )

    test_roc_auc = roc_auc_score(
        y_test,
        test_probabilities,
    )


    print(
        f"Validation PR-AUC = "
        f"{val_pr_auc:.4f}"
    )

    print(
        f"Test PR-AUC       = "
        f"{test_pr_auc:.4f}"
    )

    print(
        f"Test ROC-AUC      = "
        f"{test_roc_auc:.4f}"
    )


    for fpr_cap in FPR_CAPS:

        best = select_threshold_under_cap(
            y_val,
            val_probabilities,
            fpr_cap,
        )


        if best is None:
            continue


        threshold = best["threshold"]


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
            f"FPR CAP = "
            f"{fpr_cap * 100:.1f}%"
        )

        print(
            f"Threshold = "
            f"{threshold:.2f}"
        )

        print(
            "VAL -> "
            f"P={val_metrics['precision']:.4f} | "
            f"R={val_metrics['recall']:.4f} | "
            f"F1={val_metrics['f1']:.4f} | "
            f"FP={val_metrics['fp']} | "
            f"FN={val_metrics['fn']} | "
            f"TP={val_metrics['tp']} | "
            f"FPR={val_metrics['fpr']:.4f}"
        )

        print(
            "TEST -> "
            f"P={test_metrics['precision']:.4f} | "
            f"R={test_metrics['recall']:.4f} | "
            f"F1={test_metrics['f1']:.4f} | "
            f"FP={test_metrics['fp']} | "
            f"FN={test_metrics['fn']} | "
            f"TP={test_metrics['tp']} | "
            f"FPR={test_metrics['fpr']:.4f}"
        )


        all_results.append(
            {
                "method":
                    method_name,

                "final_train_positives":
                    final_positive_count,

                "synthetic_added":
                    synthetic_added,

                "fpr_cap":
                    fpr_cap,

                "threshold":
                    threshold,

                "val_precision":
                    val_metrics["precision"],

                "val_recall":
                    val_metrics["recall"],

                "val_f1":
                    val_metrics["f1"],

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

                "test_fpr":
                    test_metrics["fpr"],

                "test_fp":
                    test_metrics["fp"],

                "test_fn":
                    test_metrics["fn"],

                "test_tp":
                    test_metrics["tp"],

                "val_pr_auc":
                    val_pr_auc,

                "test_pr_auc":
                    test_pr_auc,

                "test_roc_auc":
                    test_roc_auc,
            }
        )


# ============================================================
# SAVE + SUMMARY
# ============================================================

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False,
)


print()
print("=" * 100)
print("FINAL TRADEOFF TABLE")
print("=" * 100)


display_cols = [
    "method",
    "fpr_cap",
    "threshold",

    "val_precision",
    "val_recall",
    "val_f1",
    "val_fp",
    "val_tp",

    "test_precision",
    "test_recall",
    "test_f1",
    "test_fp",
    "test_fn",
    "test_tp",
]


print(
    results_df[
        display_cols
    ].to_string(
        index=False
    )
)


print()
print("=" * 100)
print("POTENTIALLY USABLE CONFIGURATIONS")
print("=" * 100)


usable = results_df[
    (
        results_df["val_recall"] >= 0.50
    )
    &
    (
        results_df["val_fp"] <= 20
    )
].copy()


if len(usable) == 0:

    print(
        "No configuration achieved "
        "validation recall >= 50% "
        "with <= 20 false positives."
    )

else:

    print(
        usable[
            display_cols
        ]
        .sort_values(
            by=[
                "val_recall",
                "val_f1",
                "val_fp",
            ],
            ascending=[
                False,
                False,
                True,
            ],
        )
        .to_string(
            index=False
        )
    )


print()
print(
    f"Results saved to:\n"
    f"{OUTPUT_PATH}"
)