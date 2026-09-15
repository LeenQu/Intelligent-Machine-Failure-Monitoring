from pathlib import Path

import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTENC

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

BASE_DIR = Path(__file__).resolve().parent.parent

# Change only this line if your original dataset has another name
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"

RESULT_DIR = BASE_DIR / "results" / "poc_multiclass_v2"
DATASET_OUTPUT_DIR = RESULT_DIR / "datasets"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
DATASET_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


FEATURE_COLS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

NUMERIC_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

CATEGORICAL_COLS = ["Type"]

FLAG_COLS = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

FAILURE_TYPES = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

TYPE_MAP = {
    "L": 0,
    "M": 1,
    "H": 2,
}

INV_TYPE_MAP = {
    0: "L",
    1: "M",
    2: "H",
}


# ============================================================
# LOAD CLEAN SINGLE-LABEL FAILURE DATA
# ============================================================

def load_single_failure_data():
    """
    Load the original AI4I dataset.

    For this multiclass POC, retain only records with exactly
    one active failure-type flag.

    Rows with zero active failure flags are not failure-diagnosis
    samples.

    Rows with more than one active failure flag are excluded
    because this experiment is multiclass rather than multilabel.
    """

    df = pd.read_csv(DATA_PATH)

    print("=" * 90)
    print("POC V2 - LEAKAGE-CONTROLLED MULTICLASS EXPERIMENT")
    print("=" * 90)

    print(f"\nOriginal dataset shape: {df.shape}")

    flag_sum = df[FLAG_COLS].sum(axis=1)

    single = df[flag_sum == 1].copy()

    single["FailureType"] = single[FLAG_COLS].idxmax(axis=1)

    X = single[FEATURE_COLS].copy()
    y = single["FailureType"].copy()

    print(f"\nSingle-failure records available: {len(single)}")

    print("\nOriginal single-failure class counts:")
    print(
        y.value_counts()
        .reindex(FAILURE_TYPES)
    )

    return X, y


# ============================================================
# CREATE REAL TRAIN / TEST SPLIT FIRST
# ============================================================

def create_real_split(X, y):
    """
    IMPORTANT:
    Split the real data BEFORE any augmentation.

    The test set remains untouched by SMOTENC.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("\n" + "=" * 90)
    print("REAL TRAIN / TEST SPLIT - BEFORE AUGMENTATION")
    print("=" * 90)

    print(f"\nReal training records: {len(X_train)}")
    print(f"Real testing records : {len(X_test)}")

    print("\nReal training class counts:")
    print(
        y_train.value_counts()
        .reindex(FAILURE_TYPES)
    )

    print("\nUntouched real test class counts:")
    print(
        y_test.value_counts()
        .reindex(FAILURE_TYPES)
    )

    # Save the untouched real test set
    real_test = X_test.copy()
    real_test["FailureType"] = y_test.values
    real_test["IsSynthetic"] = False

    real_test_path = (
        DATASET_OUTPUT_DIR
        / "poc_v2_real_untouched_test.csv"
    )

    real_test.to_csv(
        real_test_path,
        index=False,
    )

    print("\nUntouched real test saved to:")
    print(real_test_path)

    return X_train, X_test, y_train, y_test


# ============================================================
# BUILD BALANCED TRAINING DATASET USING SMOTENC
# ============================================================

def build_augmented_training_dataset(
    X_train,
    y_train,
    total_size,
):
    """
    Apply SMOTENC ONLY to the real training data.

    total_size:
        1000  -> 200 per failure class
        5000  -> 1000 per failure class
        10000 -> 2000 per failure class
    """

    per_class = total_size // len(FAILURE_TYPES)

    X_numeric = X_train.copy()

    # Encode Type as categorical integer for SMOTENC
    X_numeric["Type"] = (
        X_numeric["Type"]
        .map(TYPE_MAP)
        .astype(int)
    )

    sampling_strategy = {
        failure_type: per_class
        for failure_type in FAILURE_TYPES
    }

    # Type is column index 0 and is categorical
    smotenc = SMOTENC(
        categorical_features=[0],
        sampling_strategy=sampling_strategy,
        random_state=RANDOM_STATE,
        k_neighbors=3,
    )

    X_resampled, y_resampled = smotenc.fit_resample(
        X_numeric,
        y_train,
    )

    # Convert result back to DataFrame if necessary
    X_resampled = pd.DataFrame(
        X_resampled,
        columns=FEATURE_COLS,
    )

    # Decode Type back to L / M / H
    X_resampled["Type"] = (
        pd.to_numeric(X_resampled["Type"])
        .round()
        .astype(int)
        .map(INV_TYPE_MAP)
    )

    # Restore sensible numeric types
    for col in NUMERIC_COLS:
        X_resampled[col] = pd.to_numeric(
            X_resampled[col]
        )

    # RPM and Tool Wear are integer-like AI4I variables
    X_resampled["Rotational speed [rpm]"] = (
        X_resampled["Rotational speed [rpm]"]
        .round()
        .astype(int)
    )

    X_resampled["Tool wear [min]"] = (
        X_resampled["Tool wear [min]"]
        .round()
        .astype(int)
    )

    y_resampled = pd.Series(
        y_resampled,
        name="FailureType",
    ).reset_index(drop=True)

    X_resampled = X_resampled.reset_index(drop=True)

    augmented_df = X_resampled.copy()
    augmented_df["FailureType"] = y_resampled

    # SMOTENC keeps the original samples first, then adds
    # synthetic samples. This column is for documentation only
    # and is NOT used as a model feature.
    number_real_training_rows = len(X_train)

    augmented_df["IsSynthetic"] = True
    augmented_df.loc[
        : number_real_training_rows - 1,
        "IsSynthetic"
    ] = False

    # Shuffle after marking provenance
    augmented_df = augmented_df.sample(
        frac=1,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    print("\n" + "-" * 90)
    print(
        f"BALANCED TRAINING DATASET: {total_size:,} RECORDS"
    )
    print("-" * 90)

    print("\nClass counts after SMOTENC:")
    print(
        augmented_df["FailureType"]
        .value_counts()
        .reindex(FAILURE_TYPES)
    )

    print(
        "\nReal training rows retained:",
        (~augmented_df["IsSynthetic"]).sum(),
    )

    print(
        "Synthetic training rows added:",
        augmented_df["IsSynthetic"].sum(),
    )

    output_path = (
        DATASET_OUTPUT_DIR
        / f"poc_v2_train_{total_size}.csv"
    )

    augmented_df.to_csv(
        output_path,
        index=False,
    )

    print("\nSaved augmented training dataset:")
    print(output_path)

    return augmented_df


# ============================================================
# RANDOM FOREST MODEL
# ============================================================

def create_random_forest_model():
    """
    Same model configuration is used for every experiment.
    """

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                NUMERIC_COLS,
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_COLS,
            ),
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    return model


# ============================================================
# EVALUATE ONE EXPERIMENT
# ============================================================

def evaluate_experiment(
    experiment_name,
    X_train,
    y_train,
    X_test,
    y_test,
):
    """
    Train on the supplied training dataset and evaluate
    on the SAME untouched real test set.
    """

    print("\n" + "=" * 90)
    print(f"EVALUATING: {experiment_name}")
    print("=" * 90)

    print(f"\nTraining records: {len(X_train)}")
    print(f"Real test records: {len(X_test)}")

    model = create_random_forest_model()

    model.fit(
        X_train,
        y_train,
    )

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        y_pred,
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    print("\nRESULTS")
    print("-" * 50)

    print(f"Accuracy    : {accuracy:.4f}")
    print(f"Macro F1    : {macro_f1:.4f}")
    print(f"Weighted F1 : {weighted_f1:.4f}")

    report_text = classification_report(
        y_test,
        y_pred,
        labels=FAILURE_TYPES,
        digits=4,
        zero_division=0,
    )

    print("\nPer-class results:")
    print(report_text)

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=FAILURE_TYPES,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=FAILURE_TYPES,
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            f"Actual_{x}"
            for x in FAILURE_TYPES
        ],
        columns=[
            f"Predicted_{x}"
            for x in FAILURE_TYPES
        ],
    )

    print("\nConfusion Matrix:")
    print(cm_df)

    # Save per-class metrics
    per_class_rows = []

    for failure_type in FAILURE_TYPES:
        result = report_dict[failure_type]

        per_class_rows.append(
            {
                "experiment": experiment_name,
                "failure_type": failure_type,
                "precision": result["precision"],
                "recall": result["recall"],
                "f1_score": result["f1-score"],
                "support": int(result["support"]),
            }
        )

    per_class_df = pd.DataFrame(
        per_class_rows
    )

    safe_name = (
        experiment_name
        .lower()
        .replace(" ", "_")
        .replace(",", "")
    )

    per_class_path = (
        RESULT_DIR
        / f"{safe_name}_per_class.csv"
    )

    cm_path = (
        RESULT_DIR
        / f"{safe_name}_confusion_matrix.csv"
    )

    per_class_df.to_csv(
        per_class_path,
        index=False,
    )

    cm_df.to_csv(cm_path)

    return {
        "experiment": experiment_name,
        "training_records": len(X_train),
        "real_test_records": len(X_test),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Load original single-failure records
    # --------------------------------------------------------

    X, y = load_single_failure_data()

    # --------------------------------------------------------
    # 2. Split REAL data before augmentation
    # --------------------------------------------------------

    (
        X_real_train,
        X_real_test,
        y_real_train,
        y_real_test,
    ) = create_real_split(X, y)

    all_results = []

    # --------------------------------------------------------
    # 3. BASELINE
    #    Train only on original real training data
    # --------------------------------------------------------

    baseline_result = evaluate_experiment(
        experiment_name="Original Baseline",
        X_train=X_real_train,
        y_train=y_real_train,
        X_test=X_real_test,
        y_test=y_real_test,
    )

    all_results.append(
        baseline_result
    )

    # --------------------------------------------------------
    # 4. AUGMENTED TRAINING EXPERIMENTS
    # --------------------------------------------------------

    for total_size in [
        1000,
        5000,
        10000,
    ]:

        augmented_df = (
            build_augmented_training_dataset(
                X_train=X_real_train,
                y_train=y_real_train,
                total_size=total_size,
            )
        )

        X_aug = augmented_df[
            FEATURE_COLS
        ].copy()

        y_aug = augmented_df[
            "FailureType"
        ].copy()

        result = evaluate_experiment(
            experiment_name=f"SMOTENC {total_size}",
            X_train=X_aug,
            y_train=y_aug,
            X_test=X_real_test,
            y_test=y_real_test,
        )

        all_results.append(
            result
        )

    # --------------------------------------------------------
    # 5. FINAL COMPARISON
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        all_results
    )

    comparison_path = (
        RESULT_DIR
        / "poc_v2_overall_comparison.csv"
    )

    results_df.to_csv(
        comparison_path,
        index=False,
    )

    print("\n" + "=" * 90)
    print("FINAL POC V2 COMPARISON")
    print("=" * 90)

    display_cols = [
        "experiment",
        "training_records",
        "real_test_records",
        "accuracy",
        "macro_f1",
        "weighted_f1",
    ]

    print(
        "\n",
        results_df[
            display_cols
        ].to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("IMPORTANT")
    print("=" * 90)

    print(
        "\nAll four models were evaluated on the SAME "
        "untouched real test set."
    )

    print(
        "SMOTENC was applied ONLY to the training data."
    )

    print(
        "The real test set was never augmented or resampled."
    )

    print("\nOverall comparison saved to:")
    print(comparison_path)

    print(
        "\nPOC V2 leakage-controlled experiment "
        "completed successfully."
    )


if __name__ == "__main__":
    main()