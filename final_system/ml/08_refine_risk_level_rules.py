
# ============================================================
# 08 - RISK LEVEL RULE REFINEMENT
# Test new AI4I-based risk rules and compare Torque thresholds
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TARGET = "Machine failure"

FEATURE_COLS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# Find the original AI4I dataset inside the project
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = next(
    PROJECT_ROOT.rglob("ai4i2020.csv"),
    None,
)

if DATA_PATH is None:
    raise FileNotFoundError(
        "Could not find ai4i2020.csv. "
        "Please check the dataset location."
    )

OUTPUT_PATH = (
    Path(__file__).resolve().parent
    / "risk_refinement_validation_results.csv"
)


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 75)
print("RISK LEVEL RULE REFINEMENT")
print("=" * 75)

print(f"\nDataset: {DATA_PATH}")
print(f"Original records: {len(df)}")


# ============================================================
# 3. SPLIT DATA
#
# Same split used in Stage 1:
# 60% Train
# 20% Validation
# 20% Test
#
# Test is NOT used in this experiment.
# ============================================================

X = df[FEATURE_COLS].copy()
y = df[TARGET].astype(int).copy()

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    stratify=y,
    random_state=RANDOM_STATE,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=RANDOM_STATE,
)

print("\nDataset Split:")
print(f"Training   : {len(X_train)}")
print(f"Validation : {len(X_val)}")
print(f"Test       : {len(X_test)}")

print("\nValidation Failure Distribution:")
print(y_val.value_counts().sort_index())


# ============================================================
# 4. NEW RISK RULES
# ============================================================

def calculate_risk_level(
    air_temperature,
    process_temperature,
    rotational_speed,
    torque,
    tool_wear,
    medium_torque,
    high_torque,
):

    # Calculate temperature difference
    temperature_difference = (
        process_temperature - air_temperature
    )

    # --------------------------------------------------------
    # HIGH RISK CONDITIONS
    # --------------------------------------------------------

    high_condition = (
        torque > high_torque

        or tool_wear > 240

        or (
            rotational_speed < 1380
            and temperature_difference < 8.6
        )
    )

    if high_condition:
        return "HIGH"

    # --------------------------------------------------------
    # MEDIUM RISK CONDITIONS
    # --------------------------------------------------------

    medium_condition = (
        torque >= medium_torque

        or (
            tool_wear > 200
            and tool_wear <= 240
        )
    )

    if medium_condition:
        return "MEDIUM"

    return "LOW"


# ============================================================
# 5. EVALUATION FUNCTION
# ============================================================

def evaluate_risk_rules(
    X_data,
    y_true,
    medium_torque,
    high_torque,
):

    risk_levels = []

    for _, row in X_data.iterrows():

        risk = calculate_risk_level(
            air_temperature=row[
                "Air temperature [K]"
            ],

            process_temperature=row[
                "Process temperature [K]"
            ],

            rotational_speed=row[
                "Rotational speed [rpm]"
            ],

            torque=row["Torque [Nm]"],

            tool_wear=row["Tool wear [min]"],

            medium_torque=medium_torque,

            high_torque=high_torque,
        )

        risk_levels.append(risk)

    risk_levels = np.array(risk_levels)

    y_true = np.asarray(y_true)

    # --------------------------------------------------------
    # RISK DISTRIBUTION
    # --------------------------------------------------------

    high_count = np.sum(
        risk_levels == "HIGH"
    )

    medium_count = np.sum(
        risk_levels == "MEDIUM"
    )

    low_count = np.sum(
        risk_levels == "LOW"
    )

    # --------------------------------------------------------
    # HIGH-ONLY EVALUATION
    # --------------------------------------------------------

    high_predictions = (
        risk_levels == "HIGH"
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        high_predictions,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(
        y_true,
        high_predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        high_predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        high_predictions,
        zero_division=0,
    )

    # --------------------------------------------------------
    # MEDIUM + HIGH ALERT EVALUATION
    # --------------------------------------------------------

    alert_predictions = (
        risk_levels != "LOW"
    )

    alerts = int(
        np.sum(alert_predictions)
    )

    detected = int(
        np.sum(
            (y_true == 1)
            & alert_predictions
        )
    )

    missed = int(
        np.sum(
            (y_true == 1)
            & (~alert_predictions)
        )
    )

    total_failures = int(
        np.sum(y_true == 1)
    )

    alert_recall = (
        detected / total_failures
        if total_failures > 0
        else 0
    )

    return {
        "Medium Torque": medium_torque,
        "High Torque": high_torque,

        "LOW Count": low_count,
        "MEDIUM Count": medium_count,
        "HIGH Count": high_count,

        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),

        "HIGH Precision": precision,
        "HIGH Recall": recall,
        "HIGH F1": f1,

        "Total Alerts": alerts,
        "Detected Failures": detected,
        "Missed Failures": missed,
        "Alert Recall": alert_recall,
    }


# ============================================================
# 6. TORQUE THRESHOLD EXPERIMENTS
# ============================================================

MEDIUM_TORQUE_VALUES = [
    40,
    45,
    50,
]

HIGH_TORQUE_VALUES = [
    55,
    60,
    65,
]

results = []

print("\nRunning Torque Threshold Experiments...")

for medium_torque in MEDIUM_TORQUE_VALUES:

    for high_torque in HIGH_TORQUE_VALUES:

        # HIGH threshold must be greater than MEDIUM
        if high_torque <= medium_torque:
            continue

        result = evaluate_risk_rules(
            X_data=X_val,
            y_true=y_val,
            medium_torque=medium_torque,
            high_torque=high_torque,
        )

        results.append(result)


# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 75)
print("VALIDATION RESULTS - TORQUE COMPARISON")
print("=" * 75)

display_columns = [
    "Medium Torque",
    "High Torque",
    "LOW Count",
    "MEDIUM Count",
    "HIGH Count",
    "HIGH Precision",
    "HIGH Recall",
    "HIGH F1",
    "Total Alerts",
    "Detected Failures",
    "Missed Failures",
    "Alert Recall",
]

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 8. SAVE RESULTS
# ============================================================

results_df.to_csv(
    OUTPUT_PATH,
    index=False,
)

print("\nResults saved successfully:")
print(OUTPUT_PATH)

print("\n" + "=" * 75)
print("EXPERIMENT COMPLETED")
print("Validation data was used only.")
print("Test data was NOT used.")
print("=" * 75)


# ============================================================
# 9. OLD VS NEW RISK RULES
# FINAL COMPARISON ON TEST SET
# ============================================================

def calculate_old_risk_level(row):

    torque = row["Torque [Nm]"]
    tool_wear = row["Tool wear [min]"]
    rpm = row["Rotational speed [rpm]"]

    if (
        torque > 60
        or tool_wear > 200
        or rpm < 1300
    ):
        return "HIGH"

    if torque >= 45:
        return "MEDIUM"

    return "LOW"


def calculate_new_risk_level(row):

    torque = row["Torque [Nm]"]
    tool_wear = row["Tool wear [min]"]
    rpm = row["Rotational speed [rpm]"]

    air_temp = row["Air temperature [K]"]
    process_temp = row["Process temperature [K]"]

    temperature_difference = (
        process_temp - air_temp
    )

    # HIGH conditions
    if (
        torque > 60
        or tool_wear > 240
        or (
            rpm < 1380
            and temperature_difference < 8.6
        )
    ):
        return "HIGH"

    # MEDIUM conditions
    if (
        torque >= 40
        or (
            tool_wear > 200
            and tool_wear <= 240
        )
    ):
        return "MEDIUM"

    return "LOW"


# ============================================================
# 10. COMMON EVALUATION FUNCTION
# ============================================================

def evaluate_system(name, predictions, y_true):

    predictions = np.array(predictions)
    y_true = np.asarray(y_true)

    # HIGH-only evaluation
    high_predictions = (
        predictions == "HIGH"
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        high_predictions,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(
        y_true,
        high_predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        high_predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        high_predictions,
        zero_division=0,
    )

    # MEDIUM + HIGH alerts
    alert_predictions = (
        predictions != "LOW"
    )

    total_alerts = int(
        np.sum(alert_predictions)
    )

    detected = int(
        np.sum(
            (y_true == 1)
            & alert_predictions
        )
    )

    missed = int(
        np.sum(
            (y_true == 1)
            & (~alert_predictions)
        )
    )

    total_failures = int(
        np.sum(y_true == 1)
    )

    alert_recall = (
        detected / total_failures
        if total_failures > 0
        else 0
    )

    return {
        "System": name,

        "LOW": int(np.sum(predictions == "LOW")),
        "MEDIUM": int(np.sum(predictions == "MEDIUM")),
        "HIGH": int(np.sum(predictions == "HIGH")),

        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),

        "HIGH Precision": precision,
        "HIGH Recall": recall,
        "HIGH F1": f1,

        "Total Alerts": total_alerts,
        "Detected Failures": detected,
        "Missed Failures": missed,
        "Alert Recall": alert_recall,
    }


# ============================================================
# 11. GENERATE OLD AND NEW PREDICTIONS
# ============================================================

old_predictions = [
    calculate_old_risk_level(row)
    for _, row in X_test.iterrows()
]

new_predictions = [
    calculate_new_risk_level(row)
    for _, row in X_test.iterrows()
]


# ============================================================
# 12. EVALUATE BOTH SYSTEMS
# ============================================================

old_results = evaluate_system(
    "Old Rules",
    old_predictions,
    y_test,
)

new_results = evaluate_system(
    "New Rules",
    new_predictions,
    y_test,
)

comparison_df = pd.DataFrame([
    old_results,
    new_results,
])


# ============================================================
# 13. DISPLAY COMPARISON
# ============================================================

print("\n" + "=" * 80)
print("OLD VS NEW RISK RULES - TEST SET")
print("=" * 80)

print(
    comparison_df
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 14. SAVE COMPARISON
# ============================================================

comparison_path = (
    Path(__file__).resolve().parent
    / "old_vs_new_risk_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False,
)

print("\nComparison saved to:")
print(comparison_path)

print("\n" + "=" * 80)
print("FINAL COMPARISON COMPLETED")
print("=" * 80)
