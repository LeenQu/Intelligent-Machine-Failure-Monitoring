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


# Ratios to test
SMOTENC_RATIOS = [
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
]


# ============================================================
# LOAD ORIGINAL DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 90)
print("TWF AUGMENTATION RATIO SWEEP")
print("=" * 90)

print(f"Original rows          : {len(df)}")
print(f"Original TWF positives : {int(df[TARGET].sum())}")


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
print("DATA SPLIT")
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
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


# ============================================================
# SMOTENC
# ============================================================

def apply_smotenc(train_data, target_ratio):

    X = train_data[FEATURES].copy()
    y = train_data[TARGET].astype(int).copy()

    positives = int(y.sum())
    negatives = int((y == 0).sum())

    # We want:
    #
    # positives_after /
    # (negatives + positives_after)
    # = target_ratio
    #
    # Therefore:
    #
    # positives_after =
    # target_ratio * negatives /
    # (1 - target_ratio)

    desired_positives = int(
        np.ceil(
            (target_ratio * negatives)
            / (1 - target_ratio)
        )
    )

    print(f"Original positives : {positives}")
    print(f"Original negatives : {negatives}")
    print(f"Desired positives  : {desired_positives}")

    # If target ratio is already lower than current ratio,
    # no oversampling is required.
    if desired_positives <= positives:

        print("No additional synthetic samples required.")

        return X, y

    smote = SMOTENC(
        categorical_features=[0],
        sampling_strategy={
            1: desired_positives
        },
        random_state=RANDOM_STATE,
        k_neighbors=min(
            5,
            positives - 1
        ),
    )

    X_resampled, y_resampled = smote.fit_resample(
        X,
        y,
    )

    final_positives = int(
        y_resampled.sum()
    )

    final_total = len(
        y_resampled
    )

    final_percentage = (
        final_positives
        / final_total
        * 100
    )

    synthetic_added = (
        final_positives
        - positives
    )

    print(
        f"Synthetic positives added    : "
        f"{synthetic_added}"
    )

    print(
        f"After augmentation positives : "
        f"{final_positives}"
    )

    print(
        f"After augmentation total     : "
        f"{final_total}"
    )

    print(
        f"Positive percentage           : "
        f"{final_percentage:.2f}%"
    )

    return X_resampled, y_resampled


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

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()

        rows.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )

    result_df = pd.DataFrame(
        rows
    )

    # IMPORTANT:
    # Select using VALIDATION only.
    #
    # Primary criterion = highest F1
    # Tie-breaker = higher recall
    # Second tie-breaker = fewer false positives

    best = result_df.sort_values(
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

    false_positive_rate = (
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
        "false_positive_rate": false_positive_rate,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


# ============================================================
# COMMON VALIDATION / TEST DATA
# ============================================================

X_val = val_df[
    FEATURES
].copy()

y_val = val_df[
    TARGET
].astype(int).copy()

X_test = test_df[
    FEATURES
].copy()

y_test = test_df[
    TARGET
].astype(int).copy()


# ============================================================
# EXPERIMENT LIST
# ============================================================

experiments = [
    {
        "name": "Weighted XGBoost",
        "method": "weighted",
        "ratio": None,
    }
]

for ratio in SMOTENC_RATIOS:

    experiments.append(
        {
            "name": (
                f"SMOTENC "
                f"{int(ratio * 100)}%"
            ),
            "method": "smotenc",
            "ratio": ratio,
        }
    )


# ============================================================
# RUN EXPERIMENTS
# ============================================================

all_results = []


for experiment in experiments:

    print()
    print("=" * 90)
    print(
        f"METHOD: "
        f"{experiment['name']}"
    )
    print("=" * 90)

    # --------------------------------------------------------
    # WEIGHTED XGBOOST
    # --------------------------------------------------------

    if experiment["method"] == "weighted":

        X_train = train_df[
            FEATURES
        ].copy()

        y_train = train_df[
            TARGET
        ].astype(int).copy()

        positives = int(
            y_train.sum()
        )

        negatives = int(
            (y_train == 0).sum()
        )

        scale_pos_weight = (
            negatives / positives
        )

        synthetic_added = 0

        final_positive_percentage = (
            positives
            / len(y_train)
            * 100
        )

        print(
            f"Train positives       : "
            f"{positives}"
        )

        print(
            f"Train negatives       : "
            f"{negatives}"
        )

        print(
            f"scale_pos_weight      : "
            f"{scale_pos_weight:.4f}"
        )

    # --------------------------------------------------------
    # SMOTENC
    # --------------------------------------------------------

    else:

        original_positives = int(
            train_df[TARGET].sum()
        )

        X_train, y_train = apply_smotenc(
            train_df,
            experiment["ratio"],
        )

        final_positives = int(
            y_train.sum()
        )

        synthetic_added = (
            final_positives
            - original_positives
        )

        final_positive_percentage = (
            y_train.mean()
            * 100
        )

        # Do NOT combine extreme class weighting
        # with SMOTENC here.
        scale_pos_weight = 1.0


    # ========================================================
    # MODEL
    # ========================================================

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
                    scale_pos_weight=scale_pos_weight,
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


    # ========================================================
    # PROBABILITIES
    # ========================================================

    val_prob = model.predict_proba(
        X_val
    )[:, 1]

    test_prob = model.predict_proba(
        X_test
    )[:, 1]


    # ========================================================
    # SELECT THRESHOLD USING VALIDATION ONLY
    # ========================================================

    best_threshold = find_best_threshold(
        y_val,
        val_prob,
    )

    threshold = float(
        best_threshold["threshold"]
    )


    # ========================================================
    # EVALUATION
    # ========================================================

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


    # ========================================================
    # PRINT RESULT
    # ========================================================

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
        f"FPR={val_metrics['false_positive_rate']:.4f}"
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
        f"FPR={test_metrics['false_positive_rate']:.4f}"
    )


    # ========================================================
    # SAVE RESULT
    # ========================================================

    all_results.append(
        {
            "method": experiment["name"],

            "target_ratio": (
                experiment["ratio"]
                if experiment["ratio"] is not None
                else 0
            ),

            "synthetic_positives_added":
                synthetic_added,

            "final_train_positive_pct":
                final_positive_percentage,

            "threshold":
                threshold,

            "val_precision":
                val_metrics["precision"],

            "val_recall":
                val_metrics["recall"],

            "val_f1":
                val_metrics["f1"],

            "val_roc_auc":
                val_metrics["roc_auc"],

            "val_pr_auc":
                val_metrics["pr_auc"],

            "val_fpr":
                val_metrics[
                    "false_positive_rate"
                ],

            "val_tn":
                val_metrics["tn"],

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
                test_metrics[
                    "false_positive_rate"
                ],

            "test_tn":
                test_metrics["tn"],

            "test_fp":
                test_metrics["fp"],

            "test_fn":
                test_metrics["fn"],

            "test_tp":
                test_metrics["tp"],
        }
    )


# ============================================================
# FINAL TABLE
# ============================================================

results_df = pd.DataFrame(
    all_results
)

print()
print("=" * 90)
print("FINAL TWF RATIO COMPARISON")
print("=" * 90)

display_columns = [
    "method",
    "target_ratio",
    "synthetic_positives_added",
    "threshold",
    "val_precision",
    "val_recall",
    "val_f1",
    "val_pr_auc",
    "val_fp",
    "val_fn",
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
        display_columns
    ].to_string(
        index=False
    )
)


# ============================================================
# VALIDATION RANKING
# ============================================================

print()
print("=" * 90)
print("RANKING BASED ON VALIDATION")
print("=" * 90)

validation_ranking = (
    results_df.sort_values(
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

print(
    validation_ranking[
        [
            "method",
            "val_precision",
            "val_recall",
            "val_f1",
            "val_pr_auc",
            "val_fp",
            "val_fn",
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# LOW FALSE-ALARM VIEW
# ============================================================

print()
print("=" * 90)
print("LOW FALSE-ALARM COMPARISON")
print("=" * 90)

low_fp_view = (
    results_df.sort_values(
        [
            "val_fp",
            "val_f1",
        ],
        ascending=[
            True,
            False,
        ],
    )
)

print(
    low_fp_view[
        [
            "method",
            "val_fp",
            "val_precision",
            "val_recall",
            "val_f1",
            "test_fp",
            "test_precision",
            "test_recall",
            "test_f1",
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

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
    / "twf_ratio_sweep_comparison.csv"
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