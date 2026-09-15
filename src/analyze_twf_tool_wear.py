from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"

OUTPUT_DIR = BASE_DIR / "results" / "twf_tool_wear_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_PATH = OUTPUT_DIR / "twf_tool_wear_summary.csv"
BINS_PATH = OUTPUT_DIR / "twf_tool_wear_bins.csv"

RANDOM_STATE = 42

WEAR_COLUMN = "Tool wear [min]"
TARGET = "TWF"


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 100)
print("TWF / TOOL WEAR ANALYSIS")
print("=" * 100)

print(f"Dataset rows : {len(df)}")
print(f"TWF = 1      : {int(df[TARGET].sum())}")
print(f"TWF = 0      : {int((df[TARGET] == 0).sum())}")

print(
    f"Tool wear range: "
    f"{df[WEAR_COLUMN].min()} "
    f"to {df[WEAR_COLUMN].max()} min"
)


# ============================================================
# SAME DEVELOPMENT SPLIT USED IN PREVIOUS EXPERIMENTS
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

# We intentionally do not use the test set for choosing logic.

print()
print("=" * 100)
print("DEVELOPMENT DATA")
print("=" * 100)

print(
    f"Train: {len(train_df)} rows | "
    f"TWF positives = {int(train_df[TARGET].sum())}"
)

print(
    f"Validation: {len(val_df)} rows | "
    f"TWF positives = {int(val_df[TARGET].sum())}"
)

print("Test set is intentionally not used in this analysis.")


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

def wear_statistics(data, label):
    subset = data[data[TARGET] == label][WEAR_COLUMN]

    return {
        "group": "TWF" if label == 1 else "Non-TWF",
        "count": len(subset),
        "min": subset.min(),
        "q25": subset.quantile(0.25),
        "median": subset.median(),
        "mean": subset.mean(),
        "q75": subset.quantile(0.75),
        "max": subset.max(),
    }


summary = pd.DataFrame(
    [
        wear_statistics(train_df, 0),
        wear_statistics(train_df, 1),
    ]
)

print()
print("=" * 100)
print("TRAIN TOOL WEAR STATISTICS")
print("=" * 100)

print(summary.to_string(index=False))

summary.to_csv(
    SUMMARY_PATH,
    index=False,
)


# ============================================================
# SHOW ALL TWF TOOL WEAR VALUES
# ============================================================

twf_train_values = sorted(
    train_df.loc[
        train_df[TARGET] == 1,
        WEAR_COLUMN
    ].tolist()
)

twf_val_values = sorted(
    val_df.loc[
        val_df[TARGET] == 1,
        WEAR_COLUMN
    ].tolist()
)

print()
print("=" * 100)
print("ACTUAL TWF TOOL WEAR VALUES")
print("=" * 100)

print()
print("TRAIN TWF values:")
print(twf_train_values)

print()
print("VALIDATION TWF values:")
print(twf_val_values)


# ============================================================
# TOOL WEAR BINS
# ============================================================

# These bins are for analysis.
# 200-240 is especially important because it corresponds
# to the documented TWF generation region in AI4I.

BIN_EDGES = [
    -np.inf,
    160,
    180,
    200,
    220,
    241,
    np.inf,
]

BIN_LABELS = [
    "<160",
    "160-179",
    "180-199",
    "200-219",
    "220-240",
    ">240",
]


def analyze_bins(data, split_name):

    temp = data.copy()

    temp["wear_bin"] = pd.cut(
        temp[WEAR_COLUMN],
        bins=BIN_EDGES,
        labels=BIN_LABELS,
        right=False,
    )

    grouped = (
        temp
        .groupby(
            "wear_bin",
            observed=False
        )
        .agg(
            total_rows=(TARGET, "size"),
            twf_cases=(TARGET, "sum"),
        )
        .reset_index()
    )

    grouped["non_twf_cases"] = (
        grouped["total_rows"]
        - grouped["twf_cases"]
    )

    grouped["twf_rate"] = np.where(
        grouped["total_rows"] > 0,
        grouped["twf_cases"]
        / grouped["total_rows"],
        0,
    )

    grouped["split"] = split_name

    return grouped


train_bins = analyze_bins(
    train_df,
    "Train",
)

val_bins = analyze_bins(
    val_df,
    "Validation",
)

bins_df = pd.concat(
    [
        train_bins,
        val_bins,
    ],
    ignore_index=True,
)

print()
print("=" * 100)
print("TOOL WEAR BINS")
print("=" * 100)

print(
    bins_df[
        [
            "split",
            "wear_bin",
            "total_rows",
            "twf_cases",
            "non_twf_cases",
            "twf_rate",
        ]
    ].to_string(
        index=False
    )
)

bins_df.to_csv(
    BINS_PATH,
    index=False,
)


# ============================================================
# DOCUMENTED TWF WINDOW: 200-240
# ============================================================

def window_analysis(data, split_name):

    inside_window = data[
        data[WEAR_COLUMN].between(
            200,
            240,
            inclusive="both",
        )
    ]

    outside_window = data[
        ~data[WEAR_COLUMN].between(
            200,
            240,
            inclusive="both",
        )
    ]

    inside_twf = int(
        inside_window[TARGET].sum()
    )

    outside_twf = int(
        outside_window[TARGET].sum()
    )

    inside_total = len(inside_window)
    outside_total = len(outside_window)

    inside_rate = (
        inside_twf / inside_total
        if inside_total > 0
        else 0
    )

    outside_rate = (
        outside_twf / outside_total
        if outside_total > 0
        else 0
    )

    print()
    print(f"{split_name}:")
    print(
        f"Inside 200-240 -> "
        f"Rows={inside_total}, "
        f"TWF={inside_twf}, "
        f"TWF rate={inside_rate:.4%}"
    )

    print(
        f"Outside 200-240 -> "
        f"Rows={outside_total}, "
        f"TWF={outside_twf}, "
        f"TWF rate={outside_rate:.4%}"
    )


print()
print("=" * 100)
print("DOCUMENTED 200-240 MINUTE WINDOW")
print("=" * 100)

window_analysis(
    train_df,
    "TRAIN",
)

window_analysis(
    val_df,
    "VALIDATION",
)


# ============================================================
# SIMPLE CONDITION-BASED RISK LOGIC
# ============================================================

def tool_wear_status(tool_wear):

    if tool_wear < 180:
        return "Normal"

    elif tool_wear < 200:
        return "Maintenance Warning"

    elif tool_wear <= 240:
        return "High Tool Wear Risk"

    else:
        return "Very High Tool Wear"


for split_name, data in [
    ("Train", train_df),
    ("Validation", val_df),
]:

    temp = data.copy()

    temp["tool_wear_status"] = (
        temp[WEAR_COLUMN]
        .apply(tool_wear_status)
    )

    status_summary = (
        temp
        .groupby(
            "tool_wear_status"
        )
        .agg(
            rows=(TARGET, "size"),
            twf_cases=(TARGET, "sum"),
        )
        .reset_index()
    )

    status_summary["twf_rate"] = (
        status_summary["twf_cases"]
        / status_summary["rows"]
    )

    print()
    print("=" * 100)
    print(f"{split_name.upper()} RISK STATUS")
    print("=" * 100)

    print(
        status_summary.to_string(
            index=False
        )
    )


# ============================================================
# IMPORTANT NOTE
# ============================================================

print()
print("=" * 100)
print("INTERPRETATION NOTE")
print("=" * 100)

print(
    """
This analysis does NOT claim that Tool Wear Risk is a new
machine-learning classifier for TWF.

The purpose is to provide a condition-based maintenance warning
using the Tool wear measurement.

The 200-240 minute region is based on the documented AI4I TWF
generation mechanism.

The 180-minute warning boundary is only a project-defined early
warning point (20 minutes before the documented 200-minute
region). It must not be presented as an official AI4I threshold.

RNF is not handled by this rule.
"""
)

print()
print("Saved:")
print(SUMMARY_PATH)
print(BINS_PATH)