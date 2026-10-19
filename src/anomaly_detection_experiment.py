from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"

RESULTS_DIR = BASE_DIR / "results" / "anomaly_detection"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

df = df.rename(
    columns={
        "Air temperature [K]": "air_temp",
        "Process temperature [K]": "process_temp",
        "Rotational speed [rpm]": "rpm",
        "Torque [Nm]": "torque",
        "Tool wear [min]": "tool_wear",
        "Machine failure": "machine_failure",
    }
)


# ============================================================
# 3. FEATURES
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

X = df[feature_columns].copy()


# ============================================================
# 4. SHARED TRAIN / VALIDATION / TEST SPLIT
# ============================================================

all_indices = np.arange(len(df))

train_indices, temp_indices = train_test_split(
    all_indices,
    test_size=0.40,
    stratify=df["machine_failure"],
    random_state=42,
)

val_indices, test_indices = train_test_split(
    temp_indices,
    test_size=0.50,
    stratify=df.loc[temp_indices, "machine_failure"],
    random_state=42,
)

X_train = X.iloc[train_indices].copy()
X_val = X.iloc[val_indices].copy()
X_test = X.iloc[test_indices].copy()

df_train = df.iloc[train_indices].copy()
df_val = df.iloc[val_indices].copy()
df_test = df.iloc[test_indices].copy()


print("=" * 70)
print("ANOMALY DETECTION EXPERIMENT")
print("=" * 70)

print(f"Training samples   : {len(df_train)}")
print(f"Validation samples : {len(df_val)}")
print(f"Test samples       : {len(df_test)}")


# ============================================================
# 5. KEEP ONLY NORMAL MACHINES FOR ISOLATION FOREST TRAINING
# ============================================================

normal_train_mask = df_train["machine_failure"] == 0

X_train_normal = X_train.loc[normal_train_mask].copy()

print()
print(f"Normal samples used for Isolation Forest training: "
      f"{len(X_train_normal)}")


# ============================================================
# 6. PREPROCESSING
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
                handle_unknown="ignore",
                sparse_output=False,
            ),
            categorical_features,
        ),
    ]
)

X_train_normal_processed = preprocessor.fit_transform(
    X_train_normal
)

X_val_processed = preprocessor.transform(
    X_val
)

X_test_processed = preprocessor.transform(
    X_test
)


# ============================================================
# 7. TRAIN ISOLATION FOREST
# ============================================================

model = IsolationForest(
    n_estimators=300,
    contamination="auto",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train_normal_processed)


# ============================================================
# 8. ANOMALY SCORES
# ============================================================

# Isolation Forest decision_function:
# higher = more normal
# lower = more anomalous
#
# We multiply by -1 so:
# higher score = more anomalous

val_scores = -model.decision_function(
    X_val_processed
)

test_scores = -model.decision_function(
    X_test_processed
)


# ============================================================
# 9. THRESHOLD SELECTION
# ============================================================

def select_threshold(y_true, scores):

    candidate_thresholds = np.unique(
        np.quantile(
            scores,
            np.linspace(0.00, 1.00, 201)
        )
    )

    rows = []

    for threshold in candidate_thresholds:

        predictions = (
            scores >= threshold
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

    threshold_df = pd.DataFrame(rows)

    best_row = threshold_df.sort_values(
        ["f1", "recall"],
        ascending=False,
    ).iloc[0]

    return best_row, threshold_df


# ============================================================
# 10. EVALUATION
# ============================================================

def evaluate(y_true, scores, threshold):

    predictions = (
        scores >= threshold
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
        scores,
    )

    pr_auc = average_precision_score(
        y_true,
        scores,
    )

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# 11. TEST TWF AND RNF
# ============================================================

targets = ["TWF", "RNF"]

final_results = []

for target in targets:

    print()
    print("=" * 70)
    print(f"TARGET: {target}")
    print("=" * 70)

    y_val = df_val[target].astype(int).values
    y_test = df_test[target].astype(int).values

    print(
        f"Validation positives : {int(y_val.sum())}"
    )

    print(
        f"Test positives       : {int(y_test.sum())}"
    )

    best_row, threshold_df = select_threshold(
        y_val,
        val_scores,
    )

    threshold = float(
        best_row["threshold"]
    )

    val_metrics = evaluate(
        y_val,
        val_scores,
        threshold,
    )

    test_metrics = evaluate(
        y_test,
        test_scores,
        threshold,
    )

    print()
    print(
        f"Selected anomaly threshold : "
        f"{threshold:.6f}"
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

    final_results.append(
        {
            "target": target,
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

            "tn": test_metrics["tn"],
            "fp": test_metrics["fp"],
            "fn": test_metrics["fn"],
            "tp": test_metrics["tp"],
        }
    )

    threshold_df.to_csv(
        RESULTS_DIR /
        f"{target.lower()}_anomaly_thresholds.csv",
        index=False,
    )


# ============================================================
# 12. SAVE FINAL RESULTS
# ============================================================

results_df = pd.DataFrame(
    final_results
)

output_path = (
    RESULTS_DIR /
    "anomaly_detection_results.csv"
)

results_df.to_csv(
    output_path,
    index=False,
)


print()
print("=" * 70)
print("FINAL ANOMALY DETECTION RESULTS")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)

print()
print(f"Results saved to:")
print(output_path)

print()
print("Experiment completed successfully.")