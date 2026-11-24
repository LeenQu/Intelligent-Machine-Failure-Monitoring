
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ==================================================
# CONFIG
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"

RESULT_DIR = (
    BASE_DIR
    / "final_system"
    / "results"
    / "risk_level"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEATURE_COLS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

TARGET = "Machine failure"

MEDIUM_THRESHOLD = 45
HIGH_THRESHOLD = 60

# ==================================================
# LOAD DATA
# ==================================================

df = pd.read_csv(DATA_PATH)

X = df[FEATURE_COLS].copy()
y = df[TARGET].astype(int).copy()

# ==================================================
# RECREATE THE SAME STAGE 1 SPLIT
# ==================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    stratify=y,
    random_state=RANDOM_STATE
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=RANDOM_STATE
)

# ==================================================
# RISK LEVEL CLASSIFICATION
# ==================================================

risk = pd.Series("LOW", index=X_test.index)

high_condition = (
    (X_test["Torque [Nm]"] > HIGH_THRESHOLD)
    | (X_test["Tool wear [min]"] > 200)
    | (X_test["Rotational speed [rpm]"] < 1300)
)

medium_condition = (
    ~high_condition
    & (X_test["Torque [Nm]"] >= MEDIUM_THRESHOLD)
)

risk.loc[medium_condition] = "MEDIUM"
risk.loc[high_condition] = "HIGH"

# ==================================================
# RISK DISTRIBUTION
# ==================================================

print("=" * 60)
print("RISK LEVEL TEST RESULTS")
print("=" * 60)

print(f"\nTest records: {len(X_test)}")

print("\nRisk distribution:")
print(risk.value_counts().reindex(
    ["LOW", "MEDIUM", "HIGH"],
    fill_value=0
))

# ==================================================
# HIGH-ONLY EVALUATION
# ==================================================

high_pred = (risk == "HIGH").astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    high_pred,
    labels=[0, 1]
).ravel()

print("\nHIGH-ONLY RESULTS")
print(f"TP: {tp}")
print(f"FP: {fp}")
print(f"FN: {fn}")
print(f"TN: {tn}")

print(f"Precision: {precision_score(y_test, high_pred, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, high_pred, zero_division=0):.4f}")
print(f"F1-score:  {f1_score(y_test, high_pred, zero_division=0):.4f}")

# ==================================================
# MEDIUM + HIGH ALERT EVALUATION
# ==================================================

alert_pred = (risk != "LOW").astype(int)

tn_a, fp_a, fn_a, tp_a = confusion_matrix(
    y_test,
    alert_pred,
    labels=[0, 1]
).ravel()

alerts = int(alert_pred.sum())
detected = int(tp_a)
missed = int(fn_a)

alert_recall = recall_score(
    y_test,
    alert_pred,
    zero_division=0
)

print("\nMEDIUM + HIGH ALERT RESULTS")
print(f"Total alerts: {alerts}")
print(f"Detected failures: {detected}")
print(f"Missed failures: {missed}")
print(f"Alert Recall: {alert_recall:.4f}")

# ==================================================
# SAVE RESULTS
# ==================================================

results = pd.DataFrame([{
    "medium_threshold": MEDIUM_THRESHOLD,
    "high_threshold": HIGH_THRESHOLD,
    "test_records": len(X_test),
    "low_count": int((risk == "LOW").sum()),
    "medium_count": int((risk == "MEDIUM").sum()),
    "high_count": int((risk == "HIGH").sum()),
    "high_tp": int(tp),
    "high_fp": int(fp),
    "high_fn": int(fn),
    "high_tn": int(tn),
    "high_precision": precision_score(y_test, high_pred, zero_division=0),
    "high_recall": recall_score(y_test, high_pred, zero_division=0),
    "high_f1": f1_score(y_test, high_pred, zero_division=0),
    "total_alerts": alerts,
    "detected_failures": detected,
    "missed_failures": missed,
    "alert_recall": alert_recall
}])

results.to_csv(
    RESULT_DIR / "risk_level_test_results.csv",
    index=False
)

print("\nResults saved successfully.")
print(RESULT_DIR / "risk_level_test_results.csv")
