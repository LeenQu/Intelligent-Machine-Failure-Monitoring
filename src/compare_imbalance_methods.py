from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from xgboost import XGBClassifier

from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.ensemble import BalancedRandomForestClassifier


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"
RESULTS_DIR = BASE_DIR / "results" / "imbalance_comparison"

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
# 3. FEATURES AND TARGETS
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

targets = [
    "machine_failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

X = df[feature_columns].copy()

# SMOTENC needs to know that Type is categorical
X["Type"] = X["Type"].astype("category")


# ============================================================
# 4. CREATE ONE SHARED TRAIN / VALIDATION / TEST SPLIT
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

X_train_original = X.iloc[train_indices].copy()
X_val_original = X.iloc[val_indices].copy()
X_test_original = X.iloc[test_indices].copy()


print("=" * 70)
print("SHARED DATA SPLIT")
print("=" * 70)
print(f"Training samples   : {len(train_indices)}")
print(f"Validation samples : {len(val_indices)}")
print(f"Test samples       : {len(test_indices)}")
print()


# ============================================================
# 5. PREPROCESSING FUNCTION
# ============================================================

def create_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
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


# ============================================================
# 6. XGBOOST FUNCTION
# ============================================================

def create_xgboost(scale_pos_weight=1.0):
    return XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )


# ============================================================
# 7. THRESHOLD SELECTION
# ============================================================

def select_threshold(y_true, probabilities, target_name):
    rows = []

    for threshold in np.arange(0.05, 0.96, 0.01):
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_true, predictions, zero_division=0
        )
        recall = recall_score(
            y_true, predictions, zero_division=0
        )
        f1 = f1_score(
            y_true, predictions, zero_division=0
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

    # For the main binary failure detector,
    # prioritize recall >= 80%, then choose highest F1.
    if target_name == "machine_failure":
        eligible = threshold_df[
            threshold_df["recall"] >= 0.80
        ]

        if len(eligible) > 0:
            best_row = eligible.sort_values(
                ["f1", "recall"],
                ascending=False,
            ).iloc[0]
        else:
            best_row = threshold_df.sort_values(
                ["f1", "recall"],
                ascending=False,
            ).iloc[0]

    # For rare failure types, choose maximum validation F1.
    else:
        best_row = threshold_df.sort_values(
            ["f1", "recall"],
            ascending=False,
        ).iloc[0]

    return float(best_row["threshold"]), threshold_df


# ============================================================
# 8. EVALUATION FUNCTION
# ============================================================

def evaluate(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        y_true, predictions, zero_division=0
    )

    recall = recall_score(
        y_true, predictions, zero_division=0
    )

    f1 = f1_score(
        y_true, predictions, zero_division=0
    )

    # These metrics use probabilities, not the selected threshold.
    if len(np.unique(y_true)) == 2:
        roc_auc = roc_auc_score(y_true, probabilities)
        pr_auc = average_precision_score(y_true, probabilities)
    else:
        roc_auc = np.nan
        pr_auc = np.nan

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
# 9. STORAGE FOR FINAL RESULTS
# ============================================================

all_results = []


# ============================================================
# 10. RUN EXPERIMENTS FOR EACH TARGET
# ============================================================

for target in targets:

    print("\n")
    print("=" * 70)
    print(f"TARGET: {target}")
    print("=" * 70)

    y = df[target].astype(int)

    y_train = y.iloc[train_indices].copy()
    y_val = y.iloc[val_indices].copy()
    y_test = y.iloc[test_indices].copy()

    print(f"Train positives      : {int(y_train.sum())}")
    print(f"Validation positives : {int(y_val.sum())}")
    print(f"Test positives       : {int(y_test.sum())}")

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    if positive_count == 0:
        print("SKIPPED: No positive training samples.")
        continue

    scale_pos_weight = negative_count / positive_count

    print(f"Train negatives      : {negative_count}")
    print(f"scale_pos_weight     : {scale_pos_weight:.4f}")
    print()


    # ========================================================
    # METHOD 1: WEIGHTED XGBOOST
    # ========================================================

    method_name = "Weighted XGBoost"

    print("-" * 70)
    print(f"METHOD: {method_name}")
    print("-" * 70)

    preprocessor = create_preprocessor()

    X_train = preprocessor.fit_transform(X_train_original)
    X_val = preprocessor.transform(X_val_original)
    X_test = preprocessor.transform(X_test_original)

    model = create_xgboost(
        scale_pos_weight=scale_pos_weight
    )

    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]

    threshold, threshold_df = select_threshold(
        y_val,
        val_prob,
        target,
    )

    val_metrics = evaluate(
        y_val,
        val_prob,
        threshold,
    )

    test_prob = model.predict_proba(X_test)[:, 1]

    test_metrics = evaluate(
        y_test,
        test_prob,
        threshold,
    )

    print(f"Selected threshold : {threshold:.2f}")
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
        "CM         -> "
        f"TN={test_metrics['tn']} | "
        f"FP={test_metrics['fp']} | "
        f"FN={test_metrics['fn']} | "
        f"TP={test_metrics['tp']}"
    )

    all_results.append(
        {
            "target": target,
            "method": method_name,
            "threshold": threshold,
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
            "tn": test_metrics["tn"],
            "fp": test_metrics["fp"],
            "fn": test_metrics["fn"],
            "tp": test_metrics["tp"],
        }
    )


    # ========================================================
    # METHOD 2: RANDOM OVERSAMPLING + XGBOOST
    # ========================================================

    method_name = "XGBoost + Random Oversampling"

    print()
    print("-" * 70)
    print(f"METHOD: {method_name}")
    print("-" * 70)

    ros = RandomOverSampler(
        random_state=42
    )

    X_ros, y_ros = ros.fit_resample(
        X_train_original,
        y_train,
    )

    print(
        "Before ROS:",
        dict(Counter(y_train))
    )

    print(
        "After ROS :",
        dict(Counter(y_ros))
    )

    preprocessor = create_preprocessor()

    X_train_ros = preprocessor.fit_transform(X_ros)
    X_val_ros = preprocessor.transform(X_val_original)
    X_test_ros = preprocessor.transform(X_test_original)

    model = create_xgboost(
        scale_pos_weight=1.0
    )

    model.fit(
        X_train_ros,
        y_ros,
    )

    val_prob = model.predict_proba(X_val_ros)[:, 1]

    threshold, threshold_df = select_threshold(
        y_val,
        val_prob,
        target,
    )

    val_metrics = evaluate(
        y_val,
        val_prob,
        threshold,
    )

    test_prob = model.predict_proba(X_test_ros)[:, 1]

    test_metrics = evaluate(
        y_test,
        test_prob,
        threshold,
    )

    print(f"Selected threshold : {threshold:.2f}")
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
        "CM         -> "
        f"TN={test_metrics['tn']} | "
        f"FP={test_metrics['fp']} | "
        f"FN={test_metrics['fn']} | "
        f"TP={test_metrics['tp']}"
    )

    all_results.append(
        {
            "target": target,
            "method": method_name,
            "threshold": threshold,
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
            "tn": test_metrics["tn"],
            "fp": test_metrics["fp"],
            "fn": test_metrics["fn"],
            "tp": test_metrics["tp"],
        }
    )


    # ========================================================
    # METHOD 3: SMOTENC + XGBOOST
    # ========================================================

    method_name = "XGBoost + SMOTENC"

    print()
    print("-" * 70)
    print(f"METHOD: {method_name}")
    print("-" * 70)

    # k_neighbors must be smaller than number of positive
    # training samples.
    k_neighbors = min(
        5,
        positive_count - 1,
    )

    if k_neighbors < 1:
        print("SKIPPED: Not enough positive samples for SMOTENC.")

    else:

        smote_nc = SMOTENC(
            categorical_features=["Type"],
            random_state=42,
            k_neighbors=k_neighbors,
        )

        X_smote, y_smote = smote_nc.fit_resample(
            X_train_original,
            y_train,
        )

        print(
            "Before SMOTENC:",
            dict(Counter(y_train))
        )

        print(
            "After SMOTENC :",
            dict(Counter(y_smote))
        )

        preprocessor = create_preprocessor()

        X_train_smote = preprocessor.fit_transform(X_smote)
        X_val_smote = preprocessor.transform(X_val_original)
        X_test_smote = preprocessor.transform(X_test_original)

        model = create_xgboost(
            scale_pos_weight=1.0
        )

        model.fit(
            X_train_smote,
            y_smote,
        )

        val_prob = model.predict_proba(
            X_val_smote
        )[:, 1]

        threshold, threshold_df = select_threshold(
            y_val,
            val_prob,
            target,
        )

        val_metrics = evaluate(
            y_val,
            val_prob,
            threshold,
        )

        test_prob = model.predict_proba(
            X_test_smote
        )[:, 1]

        test_metrics = evaluate(
            y_test,
            test_prob,
            threshold,
        )

        print(f"Selected threshold : {threshold:.2f}")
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
            "CM         -> "
            f"TN={test_metrics['tn']} | "
            f"FP={test_metrics['fp']} | "
            f"FN={test_metrics['fn']} | "
            f"TP={test_metrics['tp']}"
        )

        all_results.append(
            {
                "target": target,
                "method": method_name,
                "threshold": threshold,
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_pr_auc": test_metrics["pr_auc"],
                "tn": test_metrics["tn"],
                "fp": test_metrics["fp"],
                "fn": test_metrics["fn"],
                "tp": test_metrics["tp"],
            }
        )


    # ========================================================
    # METHOD 4: BALANCED RANDOM FOREST
    # ========================================================

    method_name = "Balanced Random Forest"

    print()
    print("-" * 70)
    print(f"METHOD: {method_name}")
    print("-" * 70)

    preprocessor = create_preprocessor()

    X_train_brf = preprocessor.fit_transform(
        X_train_original
    )

    X_val_brf = preprocessor.transform(
        X_val_original
    )

    X_test_brf = preprocessor.transform(
        X_test_original
    )

    model = BalancedRandomForestClassifier(
        n_estimators=300,
        sampling_strategy="all",
        replacement=True,
        bootstrap=False,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train_brf,
        y_train,
    )

    val_prob = model.predict_proba(
        X_val_brf
    )[:, 1]

    threshold, threshold_df = select_threshold(
        y_val,
        val_prob,
        target,
    )

    val_metrics = evaluate(
        y_val,
        val_prob,
        threshold,
    )

    test_prob = model.predict_proba(
        X_test_brf
    )[:, 1]

    test_metrics = evaluate(
        y_test,
        test_prob,
        threshold,
    )

    print(f"Selected threshold : {threshold:.2f}")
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
        "CM         -> "
        f"TN={test_metrics['tn']} | "
        f"FP={test_metrics['fp']} | "
        f"FN={test_metrics['fn']} | "
        f"TP={test_metrics['tp']}"
    )

    all_results.append(
        {
            "target": target,
            "method": method_name,
            "threshold": threshold,
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
            "tn": test_metrics["tn"],
            "fp": test_metrics["fp"],
            "fn": test_metrics["fn"],
            "tp": test_metrics["tp"],
        }
    )


# ============================================================
# 11. CREATE FINAL COMPARISON TABLE
# ============================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    ["target", "val_f1"],
    ascending=[True, False],
)

output_path = (
    RESULTS_DIR /
    "imbalance_methods_comparison.csv"
)

results_df.to_csv(
    output_path,
    index=False,
)


# ============================================================
# 12. PRINT FINAL TABLE
# ============================================================

print("\n")
print("=" * 70)
print("FINAL COMPARISON TABLE")
print("=" * 70)

columns_to_show = [
    "target",
    "method",
    "threshold",
    "val_f1",
    "test_precision",
    "test_recall",
    "test_f1",
    "test_roc_auc",
    "test_pr_auc",
]

print(
    results_df[columns_to_show].to_string(
        index=False
    )
)

print()
print(f"Results saved to:")
print(output_path)

print("\nExperiment completed successfully.")