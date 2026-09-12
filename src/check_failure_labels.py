import pandas as pd


# =========================================================
# 1. Load dataset
# =========================================================

df = pd.read_csv("data/ai4i2020.csv")

failure_types = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]


# =========================================================
# 2. Basic information
# =========================================================

print("=" * 70)
print("DATASET INFORMATION")
print("=" * 70)

print("Rows:", len(df))

print("\nFailure type counts:")
print(df[failure_types].sum())

print(
    "\nMachine failure count:",
    df["Machine failure"].sum()
)


# =========================================================
# 3. Check how many failure labels are active per row
# =========================================================

df["active_failure_types"] = (
    df[failure_types].sum(axis=1)
)

print("\n" + "=" * 70)
print("NUMBER OF ACTIVE FAILURE TYPES PER ROW")
print("=" * 70)

print(
    df["active_failure_types"]
    .value_counts()
    .sort_index()
)


# =========================================================
# 4. Check consistency with Machine failure
# =========================================================

df["any_failure_type"] = (
    df[failure_types].max(axis=1)
)


mismatch = df[
    df["Machine failure"]
    != df["any_failure_type"]
]


print("\n" + "=" * 70)
print("MACHINE FAILURE / FAILURE TYPE MISMATCHES")
print("=" * 70)

print(
    "Number of mismatched rows:",
    len(mismatch)
)


if len(mismatch) > 0:

    print(
        mismatch[
            [
                "UDI",
                "Product ID",
                "Type",
                "Machine failure",
                "TWF",
                "HDF",
                "PWF",
                "OSF",
                "RNF"
            ]
        ].to_string(index=False)
    )


# =========================================================
# 5. Inspect all TWF rows
# =========================================================

twf_rows = df[
    df["TWF"] == 1
]


print("\n" + "=" * 70)
print("TWF ROWS")
print("=" * 70)

print(
    "Total TWF rows:",
    len(twf_rows)
)

print(
    twf_rows[
        [
            "UDI",
            "Type",
            "Tool wear [min]",
            "Torque [Nm]",
            "Rotational speed [rpm]",
            "Machine failure",
            "TWF",
            "HDF",
            "PWF",
            "OSF",
            "RNF"
        ]
    ].to_string(index=False)
)


# =========================================================
# 6. TWF tool-wear distribution
# =========================================================

print("\n" + "=" * 70)
print("TWF TOOL WEAR STATISTICS")
print("=" * 70)

print(
    twf_rows[
        "Tool wear [min]"
    ].describe()
)


# =========================================================
# 7. Inspect all RNF rows
# =========================================================

rnf_rows = df[
    df["RNF"] == 1
]


print("\n" + "=" * 70)
print("RNF ROWS")
print("=" * 70)

print(
    "Total RNF rows:",
    len(rnf_rows)
)

print(
    rnf_rows[
        [
            "UDI",
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            "Machine failure",
            "TWF",
            "HDF",
            "PWF",
            "OSF",
            "RNF"
        ]
    ].to_string(index=False)
)


# =========================================================
# 8. RNF vs Machine failure
# =========================================================

print("\n" + "=" * 70)
print("RNF VS MACHINE FAILURE")
print("=" * 70)

print(
    pd.crosstab(
        df["RNF"],
        df["Machine failure"]
    )
)


# =========================================================
# 9. TWF vs Machine failure
# =========================================================

print("\n" + "=" * 70)
print("TWF VS MACHINE FAILURE")
print("=" * 70)

print(
    pd.crosstab(
        df["TWF"],
        df["Machine failure"]
    )
)


# =========================================================
# 10. Save suspicious rows
# =========================================================

mismatch.to_csv(
    "results/failure_label_mismatches.csv",
    index=False
)

twf_rows.to_csv(
    "results/twf_rows.csv",
    index=False
)

rnf_rows.to_csv(
    "results/rnf_rows.csv",
    index=False
)


print("\n" + "=" * 70)
print("CHECK COMPLETE")
print("=" * 70)

print(
    "Saved:\n"
    "results/failure_label_mismatches.csv\n"
    "results/twf_rows.csv\n"
    "results/rnf_rows.csv"
)