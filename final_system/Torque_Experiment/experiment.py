
import pandas as pd

# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("../data/ai4i2020.csv")

WIDTH = 100
results = []

actual = df["Machine failure"] == 1


# ============================================================
# 2. EXPERIMENT CONFIGURATIONS
# ============================================================

experiments = [

    # Experiment 1: Fix MEDIUM = 45, change HIGH
    {"Experiment": "HIGH Threshold", "MEDIUM": 45, "HIGH": 55},
    {"Experiment": "HIGH Threshold", "MEDIUM": 45, "HIGH": 60},
    {"Experiment": "HIGH Threshold", "MEDIUM": 45, "HIGH": 65},

    # Experiment 2: Fix HIGH = 60, change MEDIUM
    {"Experiment": "MEDIUM Threshold", "MEDIUM": 40, "HIGH": 60},
    {"Experiment": "MEDIUM Threshold", "MEDIUM": 45, "HIGH": 60},
    {"Experiment": "MEDIUM Threshold", "MEDIUM": 50, "HIGH": 60}
]


# ============================================================
# 3. RUN ALL EXPERIMENTS
# ============================================================

for config in experiments:

    high_threshold = config["HIGH"]
    medium_threshold = config["MEDIUM"]

    # Risk classification
    high = (
        (df["Torque [Nm]"] > high_threshold)
        | (df["Tool wear [min]"] > 200)
        | (df["Rotational speed [rpm]"] < 1300)
    )

    medium = (~high) & (
        df["Torque [Nm]"] >= medium_threshold
    )

    low = ~(high | medium)

    # --------------------------------------------------------
    # HIGH ONLY = Positive alert
    # --------------------------------------------------------

    tp = int((high & actual).sum())
    fp = int((high & ~actual).sum())
    fn = int((~high & actual).sum())
    tn = int((~high & ~actual).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    # --------------------------------------------------------
    # MEDIUM + HIGH = Alert levels
    # --------------------------------------------------------

    alerts = high | medium

    alert_tp = int((alerts & actual).sum())
    alert_fn = int((~alerts & actual).sum())

    alert_recall = (
        alert_tp / (alert_tp + alert_fn)
        if (alert_tp + alert_fn) else 0
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results.append({

        "Experiment": config["Experiment"],
        "MEDIUM Threshold": medium_threshold,
        "HIGH Threshold": high_threshold,

        "HIGH": int(high.sum()),
        "MEDIUM": int(medium.sum()),
        "LOW": int(low.sum()),

        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,

        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1": f1 * 100,

        "Alerts": int(alerts.sum()),
        "Detected": alert_tp,
        "Missed": alert_fn,
        "Alert_Recall": alert_recall * 100
    })


# ============================================================
# 4. CONVERT RESULTS TO TABLE
# ============================================================

result_df = pd.DataFrame(results)

print("\n" + "=" * WIDTH)
print("AI4I 2020 - RISK THRESHOLD EXPERIMENTS".center(WIDTH))
print("=" * WIDTH)

print(f"\nTotal records: {len(df):,}")
print(f"Actual failures: {int(actual.sum()):,}")

print("\nFixed rules:")
print("Tool wear > 200 | Speed < 1300")
print("Experiment 1: MEDIUM fixed at 45")
print("Experiment 2: HIGH fixed at 60")


# ============================================================
# 5. TABLE 1 - RISK LEVEL DISTRIBUTION
# ============================================================

print("\n" + "=" * WIDTH)
print("TABLE 1 - RISK LEVEL DISTRIBUTION")
print("=" * WIDTH)

print(
    f"{'Experiment':<20}"
    f"{'MEDIUM':>10}"
    f"{'HIGH':>10}"
    f"{'HIGH Count':>15}"
    f"{'MEDIUM Count':>15}"
    f"{'LOW Count':>15}"
)

print("-" * WIDTH)

for _, r in result_df.iterrows():

    print(
        f"{r['Experiment']:<20}"
        f"{r['MEDIUM Threshold']:>10}"
        f"{r['HIGH Threshold']:>10}"
        f"{int(r['HIGH']):>15,}"
        f"{int(r['MEDIUM']):>15,}"
        f"{int(r['LOW']):>15,}"
    )

print("=" * WIDTH)


# ============================================================
# 6. TABLE 2 - FAILURE DETECTION (HIGH ONLY)
# ============================================================

print("\n" + "=" * WIDTH)
print("TABLE 2 - FAILURE DETECTION (HIGH ONLY)")
print("=" * WIDTH)

print(
    f"{'Experiment':<20}"
    f"{'HIGH':>7}"
    f"{'TP':>8}"
    f"{'FP':>8}"
    f"{'FN':>8}"
    f"{'TN':>8}"
    f"{'Precision':>12}"
    f"{'Recall':>10}"
    f"{'F1':>9}"
)

print("-" * WIDTH)

for _, r in result_df.iterrows():

    print(
        f"{r['Experiment']:<20}"
        f"{r['HIGH Threshold']:>7}"
        f"{int(r['TP']):>8,}"
        f"{int(r['FP']):>8,}"
        f"{int(r['FN']):>8,}"
        f"{int(r['TN']):>8,}"
        f"{r['Precision']:>11.2f}%"
        f"{r['Recall']:>9.2f}%"
        f"{r['F1']:>8.2f}%"
    )

print("=" * WIDTH)


# ============================================================
# 7. TABLE 3 - MEDIUM + HIGH ALERTS
# ============================================================

print("\n" + "=" * WIDTH)
print("TABLE 3 - MEDIUM + HIGH ALERTS")
print("=" * WIDTH)

print(
    f"{'Experiment':<20}"
    f"{'MEDIUM':>10}"
    f"{'HIGH':>10}"
    f"{'Alerts':>15}"
    f"{'Detected':>15}"
    f"{'Missed':>15}"
    f"{'Recall':>13}"
)

print("-" * WIDTH)

for _, r in result_df.iterrows():

    print(
        f"{r['Experiment']:<20}"
        f"{r['MEDIUM Threshold']:>10}"
        f"{r['HIGH Threshold']:>10}"
        f"{int(r['Alerts']):>15,}"
        f"{int(r['Detected']):>15,}"
        f"{int(r['Missed']):>15,}"
        f"{r['Alert_Recall']:>12.2f}%"
    )

print("=" * WIDTH)


# ============================================================
# 8. BEST F1 RESULT
# ============================================================

best = result_df.loc[result_df["F1"].idxmax()]

print("\n" + "=" * WIDTH)
print("BEST F1-SCORE (HIGH ONLY)")
print("=" * WIDTH)

print(
    f"Experiment: {best['Experiment']}\n"
    f"MEDIUM Threshold: {best['MEDIUM Threshold']}\n"
    f"HIGH Threshold: {best['HIGH Threshold']}\n"
    f"F1-Score: {best['F1']:.2f}%"
)

print("=" * WIDTH)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

result_df.to_csv(
    "all_risk_threshold_experiments.csv",
    index=False
)

print("\nResults saved to:")
print("all_risk_threshold_experiments.csv")

print("\nNOTE:")
print("HIGH only is used for Precision, Recall and F1.")
print("MEDIUM + HIGH are used for Alert Recall.")
print("All 10,000 original records are used (exploratory results).")

print("\nEXPERIMENTS COMPLETED SUCCESSFULLY")
print("=" * WIDTH)
