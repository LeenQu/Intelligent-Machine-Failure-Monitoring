import pandas as pd

df = pd.read_csv("data/ai4i2020.csv")

print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- COLUMNS ---")
print(df.columns.tolist())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATES ---")
print(df.duplicated().sum())

print("\n--- MACHINE FAILURE ---")
print(df["Machine failure"].value_counts())

failure_columns = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

print("\n--- FAILURE TYPE COUNTS ---")
print(df[failure_columns].sum())

print("\n--- NUMBER OF FAILURE TYPES PER ROW ---")

df["failure_count"] = df[failure_columns].sum(axis=1)

print(df["failure_count"].value_counts().sort_index())

print("\n--- PRODUCT TYPE ---")
print(df["Type"].value_counts())

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

print("\n--- FEATURE STATISTICS ---")
print(df[features].describe().T)