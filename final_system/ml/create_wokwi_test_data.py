import pandas as pd
from pathlib import Path

# --------------------------------------------------
# Paths
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "ai4i2020.csv"
OUTPUT_DIR = PROJECT_ROOT / "final_system" / "data"
OUTPUT_FILE = OUTPUT_DIR / "wokwi_test_data.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load original AI4I dataset
# --------------------------------------------------
df = pd.read_csv(INPUT_FILE)

failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

# Count how many failure-type labels are active per record
df["failure_type_count"] = df[failure_columns].sum(axis=1)

# --------------------------------------------------
# Select 10 Normal records
# --------------------------------------------------
normal = (
    df[df["Machine failure"] == 0]
    .sample(n=10, random_state=42)
    .copy()
)

normal["Expected Status"] = "Normal"
normal["Expected Failure Type"] = "None"

# --------------------------------------------------
# Select 4 records from each failure type
# --------------------------------------------------
failure_samples = []

for failure_type in failure_columns:

    # RNF is handled separately because AI4I may contain
    # RNF-labelled records where Machine failure = 0.
    if failure_type == "RNF":
        candidates = df[
            (df["RNF"] == 1)
            & (df["failure_type_count"] == 1)
        ].copy()

    else:
        candidates = df[
            (df["Machine failure"] == 1)
            & (df[failure_type] == 1)
            & (df["failure_type_count"] == 1)
        ].copy()

    print(
        f"{failure_type}: "
        f"{len(candidates)} clean candidate records available"
    )

    if len(candidates) < 4:
        raise ValueError(
            f"Not enough clean samples for {failure_type}. "
            f"Available: {len(candidates)}"
        )

    sample = candidates.sample(
        n=4,
        random_state=42
    ).copy()

    # Preserve the original Machine failure label.
    sample["Expected Status"] = sample["Machine failure"].map(
        {
            0: "Normal",
            1: "Failure"
        }
    )

    sample["Expected Failure Type"] = failure_type

    failure_samples.append(sample)

# --------------------------------------------------
# Combine records
# --------------------------------------------------
test_data = pd.concat(
    [normal] + failure_samples,
    ignore_index=True
)

# Shuffle records so failure types are mixed
test_data = test_data.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# --------------------------------------------------
# Add simulation ID
# --------------------------------------------------
test_data.insert(
    0,
    "Test ID",
    [
        f"WOKWI-{i:02d}"
        for i in range(1, len(test_data) + 1)
    ]
)

# --------------------------------------------------
# Keep useful columns
# --------------------------------------------------
output_columns = [
    "Test ID",
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "Expected Status",
    "Expected Failure Type",
]

test_data = test_data[output_columns]

# --------------------------------------------------
# Save CSV
# --------------------------------------------------
test_data.to_csv(
    OUTPUT_FILE,
    index=False
)

# --------------------------------------------------
# Summary
# --------------------------------------------------
print("\n" + "=" * 60)
print("WOKWI SIMULATION TEST DATA CREATED")
print("=" * 60)

print("\nOutput file:")
print(OUTPUT_FILE)

print(f"\nTotal records: {len(test_data)}")

print("\nExpected status distribution:")
print(
    test_data["Expected Status"]
    .value_counts()
    .to_string()
)

print("\nExpected failure type distribution:")
print(
    test_data["Expected Failure Type"]
    .value_counts()
    .to_string()
)

print("\nProduct Type distribution:")
print(
    test_data["Type"]
    .value_counts()
    .to_string()
)

print("\nSelected records:")
print(
    test_data.to_string(index=False)
)

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)