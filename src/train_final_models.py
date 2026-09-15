from pathlib import Path
import json
import joblib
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

MODEL_DIR = BASE_DIR / "model" / "saved_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RESULT_DIR = BASE_DIR / "results" / "final_models"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RESULT_PATH = RESULT_DIR / "final_model_metrics.csv"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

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


# ============================================================
# FINAL MODEL DECISIONS
# ============================================================

FINAL_CONFIG = {
    "machine_failure": {
        "target": "Machine failure",
        "method": "ros",
        "threshold": 0.56,
        "filename": "machine_failure_model.joblib",
    },

    "HDF": {
        "target": "HDF",
        "method": "weighted",
        "threshold": 0.79,
        "filename": "hdf_model.joblib",
    },

    "PWF": {
        "target": "PWF",
        "method": "weighted",
        "threshold": 0.39,
        "filename": "pwf_model.joblib",
    },

    "OSF": {
        "target": "OSF",
        "method": "weighted",
        "threshold": 0.92,
        "filename": "osf_model.joblib",
    },
}


# ============================================================
# LOAD ORIGINAL DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 100)
print("FINAL MODEL TRAINING")
print("=" * 100)

print(f"Dataset rows: {len(df)}")


# ============================================================
# SAME SPLIT USED IN PREVIOUS EXPERIMENTS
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
print("Train      :", len(train_df))
print("Validation :", len(val_df))
print("Test       :", len(test_df))


# ============================================================
# PREPROCESSOR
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


# ============================================================
# XGBOOST
# ============================================================

def build_model(scale_pos_weight):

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
                    scale_pos_weight=scale_pos_weight,
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                ),
            ),
        ]
    )


# ============================================================
# METRICS
# ============================================================

def evaluate(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "roc_auc": roc_auc_score(
            y_true,
            probabilities,
        ),

        "pr_auc": average_precision_score(
            y_true,
            probabilities,
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# TRAIN FINAL MODELS
# ============================================================

all_results = []
metadata = {}

for model_name, config in FINAL_CONFIG.items():

    target = config["target"]
    method = config["method"]
    threshold = config["threshold"]

    print()
    print("=" * 100)
    print(f"MODEL: {model_name}")
    print("=" * 100)

    X_train = (
        train_df[FEATURES]
        .copy()
        .reset_index(drop=True)
    )

    y_train = (
        train_df[target]
        .astype(int)
        .reset_index(drop=True)
    )

    X_val = val_df[FEATURES].copy()
    y_val = val_df[target].astype(int).copy()

    X_test = test_df[FEATURES].copy()
    y_test = test_df[target].astype(int).copy()

    positives = int(y_train.sum())
    negatives = int((y_train == 0).sum())

    print(f"Target              : {target}")
    print(f"Method              : {method}")
    print(f"Threshold           : {threshold}")
    print(f"Train positives     : {positives}")
    print(f"Train negatives     : {negatives}")

    # --------------------------------------------------------
    # Random Oversampling
    # Machine Failure only
    # --------------------------------------------------------

    if method == "ros":

        ros = RandomOverSampler(
            random_state=RANDOM_STATE
        )

        X_train_final, y_train_final = (
            ros.fit_resample(
                X_train,
                y_train,
            )
        )

        scale_pos_weight = 1.0

        print()
        print("Random Oversampling applied")
        print(
            "Before:",
            dict(
                pd.Series(y_train)
                .value_counts()
                .sort_index()
            )
        )

        print(
            "After :",
            dict(
                pd.Series(y_train_final)
                .value_counts()
                .sort_index()
            )
        )

    # --------------------------------------------------------
    # Weighted XGBoost
    # HDF / PWF / OSF
    # --------------------------------------------------------

    elif method == "weighted":

        X_train_final = X_train
        y_train_final = y_train

        scale_pos_weight = (
            negatives / positives
        )

        print()
        print(
            f"scale_pos_weight = "
            f"{scale_pos_weight:.4f}"
        )

    else:
        raise ValueError(
            f"Unknown method: {method}"
        )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    model = build_model(
        scale_pos_weight
    )

    model.fit(
        X_train_final,
        y_train_final,
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    val_prob = model.predict_proba(
        X_val
    )[:, 1]

    val_metrics = evaluate(
        y_val,
        val_prob,
        threshold,
    )

    # --------------------------------------------------------
    # Test
    # Threshold is already frozen.
    # Test is NOT used for model selection.
    # --------------------------------------------------------

    test_prob = model.predict_proba(
        X_test
    )[:, 1]

    test_metrics = evaluate(
        y_test,
        test_prob,
        threshold,
    )

    print()
    print(
        "VALIDATION -> "
        f"P={val_metrics['precision']:.4f} | "
        f"R={val_metrics['recall']:.4f} | "
        f"F1={val_metrics['f1']:.4f} | "
        f"FP={val_metrics['fp']} | "
        f"FN={val_metrics['fn']} | "
        f"TP={val_metrics['tp']}"
    )

    print(
        "TEST       -> "
        f"P={test_metrics['precision']:.4f} | "
        f"R={test_metrics['recall']:.4f} | "
        f"F1={test_metrics['f1']:.4f} | "
        f"ROC-AUC={test_metrics['roc_auc']:.4f} | "
        f"PR-AUC={test_metrics['pr_auc']:.4f} | "
        f"FP={test_metrics['fp']} | "
        f"FN={test_metrics['fn']} | "
        f"TP={test_metrics['tp']}"
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / config["filename"]
    )

    joblib.dump(
        model,
        model_path,
    )

    print()
    print(
        f"Saved model -> {model_path}"
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    all_results.append(
        {
            "model": model_name,
            "target": target,
            "method": method,
            "threshold": threshold,

            "train_positives": positives,
            "train_negatives": negatives,

            "val_precision":
                val_metrics["precision"],

            "val_recall":
                val_metrics["recall"],

            "val_f1":
                val_metrics["f1"],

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

            "test_fp":
                test_metrics["fp"],

            "test_fn":
                test_metrics["fn"],

            "test_tp":
                test_metrics["tp"],
        }
    )

    metadata[model_name] = {
        "target": target,
        "method": method,
        "threshold": threshold,
        "model_file": config["filename"],
        "features": FEATURES,
    }


# ============================================================
# TWF / RNF SYSTEM LOGIC METADATA
# ============================================================

metadata["TWF"] = {
    "method": "condition_based_tool_wear_risk",

    "levels": {
        "normal": "<180",
        "maintenance_warning": "180-199",
        "high_tool_wear_risk": "200-240",
        "very_high_tool_wear": ">240",
    },

    "note": (
        "This is a condition-based maintenance indicator, "
        "not a TWF machine-learning classifier."
    ),
}

metadata["RNF"] = {
    "method": "unpredictable_from_available_features",

    "note": (
        "RNF is not directly predicted because the AI4I "
        "random-failure mechanism is independent of the "
        "available process parameters."
    ),
}


# ============================================================
# SAVE RESULTS + METADATA
# ============================================================

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    RESULT_PATH,
    index=False,
)

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        metadata,
        f,
        indent=4,
    )


print()
print("=" * 100)
print("FINAL MODEL SUMMARY")
print("=" * 100)

print(
    results_df[
        [
            "model",
            "method",
            "threshold",
            "val_precision",
            "val_recall",
            "val_f1",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_fp",
            "test_fn",
            "test_tp",
        ]
    ].to_string(
        index=False
    )
)

print()
print("=" * 100)
print("FINAL SYSTEM")
print("=" * 100)

print(
    """
Machine Failure -> XGBoost + Random Oversampling
HDF             -> Weighted XGBoost
PWF             -> Weighted XGBoost
OSF             -> Weighted XGBoost
TWF             -> Condition-based Tool Wear Risk
RNF             -> Unpredictable / uncertain failure handling
"""
)

print("Models saved in:")
print(MODEL_DIR)

print()
print("Metrics saved to:")
print(RESULT_PATH)

print()
print("Metadata saved to:")
print(METADATA_PATH)