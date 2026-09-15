from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    BASE_DIR
    / "results"
    / "poc_multiclass_v2"
    / "datasets"
)

RESULT_DIR = (
    BASE_DIR
    / "results"
    / "poc_multiclass_v2"
    / "xgboost"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REAL_TEST_PATH = (
    DATASET_DIR
    / "poc_v2_real_untouched_test.csv"
)

TRAIN_1000_PATH = (
    DATASET_DIR
    / "poc_v2_train_1000.csv"
)

TRAIN_5000_PATH = (
    DATASET_DIR
    / "poc_v2_train_5000.csv"
)

TRAIN_10000_PATH = (
    DATASET_DIR
    / "poc_v2_train_10000.csv"
)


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

CATEGORICAL_COLS = [
    "Type",
]

FAILURE_TYPES = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

# Fixed label mapping so XGBoost receives integer classes
LABEL_MAP = {
    "TWF": 0,
    "HDF": 1,
    "PWF": 2,
    "OSF": 3,
    "RNF": 4,
}

INV_LABEL_MAP = {
    value: key
    for key, value in LABEL_MAP.items()
}


# ============================================================
# LOAD DATA
# ============================================================

def load_datasets():

    required_paths = [
        REAL_TEST_PATH,
        TRAIN_1000_PATH,
        TRAIN_5000_PATH,
        TRAIN_10000_PATH,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found:\n{path}"
            )

    real_test = pd.read_csv(
        REAL_TEST_PATH
    )

    train_1000 = pd.read_csv(
        TRAIN_1000_PATH
    )

    train_5000 = pd.read_csv(
        TRAIN_5000_PATH
    )

    train_10000 = pd.read_csv(
        TRAIN_10000_PATH
    )

    print("=" * 90)
    print("POC V2 - XGBOOST MULTICLASS EXPERIMENT")
    print("=" * 90)

    print(
        f"\nUntouched real test records: "
        f"{len(real_test)}"
    )

    print(
        f"SMOTENC 1K training records: "
        f"{len(train_1000)}"
    )

    print(
        f"SMOTENC 5K training records: "
        f"{len(train_5000)}"
    )

    print(
        f"SMOTENC 10K training records: "
        f"{len(train_10000)}"
    )

    print("\nReal test class counts:")

    print(
        real_test["FailureType"]
        .value_counts()
        .reindex(FAILURE_TYPES)
    )

    return (
        real_test,
        train_1000,
        train_5000,
        train_10000,
    )


# ============================================================
# CREATE XGBOOST MODEL
# ============================================================

def create_xgboost_model():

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

    classifier = XGBClassifier(
        objective="multi:softprob",
        num_class=5,

        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,

        subsample=0.9,
        colsample_bytree=0.9,

        random_state=RANDOM_STATE,

        eval_metric="mlogloss",

        n_jobs=-1,
    )

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "classifier",
                classifier,
            ),
        ]
    )

    return model


# ============================================================
# EVALUATE ONE EXPERIMENT
# ============================================================

def evaluate_experiment(
    experiment_name,
    train_df,
    test_df,
):

    print("\n" + "=" * 90)
    print(
        f"EVALUATING XGBOOST: "
        f"{experiment_name}"
    )
    print("=" * 90)

    X_train = train_df[
        FEATURE_COLS
    ].copy()

    y_train_text = train_df[
        "FailureType"
    ].copy()

    X_test = test_df[
        FEATURE_COLS
    ].copy()

    y_test_text = test_df[
        "FailureType"
    ].copy()

    # Convert labels to integers for XGBoost
    y_train = (
        y_train_text
        .map(LABEL_MAP)
        .astype(int)
    )

    y_test = (
        y_test_text
        .map(LABEL_MAP)
        .astype(int)
    )

    print(
        f"\nTraining records: "
        f"{len(X_train)}"
    )

    print(
        f"Real evaluation records: "
        f"{len(X_test)}"
    )

    print("\nTraining class counts:")

    print(
        y_train_text
        .value_counts()
        .reindex(FAILURE_TYPES)
    )

    model = create_xgboost_model()

    model.fit(
        X_train,
        y_train,
    )

    y_pred = model.predict(
        X_test
    )

    # Ensure predictions are integer labels
    y_pred = np.asarray(
        y_pred,
        dtype=int,
    )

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

    print(
        f"Accuracy    : "
        f"{accuracy:.4f}"
    )

    print(
        f"Macro F1    : "
        f"{macro_f1:.4f}"
    )

    print(
        f"Weighted F1 : "
        f"{weighted_f1:.4f}"
    )

    integer_labels = list(
        range(len(FAILURE_TYPES))
    )

    report_text = classification_report(
        y_test,
        y_pred,
        labels=integer_labels,
        target_names=FAILURE_TYPES,
        digits=4,
        zero_division=0,
    )

    print("\nPer-class results:")
    print(report_text)

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=integer_labels,
        target_names=FAILURE_TYPES,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=integer_labels,
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            f"Actual_{failure_type}"
            for failure_type
            in FAILURE_TYPES
        ],
        columns=[
            f"Predicted_{failure_type}"
            for failure_type
            in FAILURE_TYPES
        ],
    )

    print("\nConfusion Matrix:")
    print(cm_df)

    # --------------------------------------------------------
    # SAVE PER-CLASS RESULTS
    # --------------------------------------------------------

    per_class_rows = []

    for failure_type in FAILURE_TYPES:

        metrics = report_dict[
            failure_type
        ]

        per_class_rows.append(
            {
                "model": "XGBoost",
                "experiment": experiment_name,
                "failure_type": failure_type,
                "precision": metrics[
                    "precision"
                ],
                "recall": metrics[
                    "recall"
                ],
                "f1_score": metrics[
                    "f1-score"
                ],
                "support": int(
                    metrics["support"]
                ),
            }
        )

    per_class_df = pd.DataFrame(
        per_class_rows
    )

    safe_name = (
        experiment_name
        .lower()
        .replace(" ", "_")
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

    cm_df.to_csv(
        cm_path
    )

    return {
        "model": "XGBoost",
        "experiment": experiment_name,
        "training_records": len(
            X_train
        ),
        "real_evaluation_records": len(
            X_test
        ),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


# ============================================================
# RANDOM FOREST REFERENCE RESULTS
# ============================================================

def create_rf_reference():

    # These are the results already produced by the
    # leakage-controlled Random Forest V2 experiment.

    return pd.DataFrame(
        [
            {
                "model": "Random Forest",
                "experiment": "Original Baseline",
                "training_records": 243,
                "real_evaluation_records": 81,
                "accuracy": 0.851852,
                "macro_f1": 0.694883,
                "weighted_f1": 0.822724,
            },
            {
                "model": "Random Forest",
                "experiment": "SMOTENC 1000",
                "training_records": 1000,
                "real_evaluation_records": 81,
                "accuracy": 0.888889,
                "macro_f1": 0.790958,
                "weighted_f1": 0.876817,
            },
            {
                "model": "Random Forest",
                "experiment": "SMOTENC 5000",
                "training_records": 5000,
                "real_evaluation_records": 81,
                "accuracy": 0.876543,
                "macro_f1": 0.778970,
                "weighted_f1": 0.864257,
            },
            {
                "model": "Random Forest",
                "experiment": "SMOTENC 10000",
                "training_records": 10000,
                "real_evaluation_records": 81,
                "accuracy": 0.876543,
                "macro_f1": 0.778970,
                "weighted_f1": 0.864257,
            },
        ]
    )


# ============================================================
# MAIN
# ============================================================

def main():

    (
        real_test,
        train_1000,
        train_5000,
        train_10000,
    ) = load_datasets()

    # --------------------------------------------------------
    # Recover the ORIGINAL REAL training records
    # from the 1K dataset.
    #
    # V2 marked original training samples with
    # IsSynthetic = False before shuffling.
    # --------------------------------------------------------

    if "IsSynthetic" not in train_1000.columns:
        raise ValueError(
            "IsSynthetic column is missing from "
            "poc_v2_train_1000.csv"
        )

    real_train = train_1000[
        train_1000["IsSynthetic"] == False
    ].copy()

    print("\n" + "=" * 90)
    print("RECOVERED ORIGINAL REAL TRAINING DATA")
    print("=" * 90)

    print(
        f"\nReal training records recovered: "
        f"{len(real_train)}"
    )

    print("\nReal training class counts:")

    print(
        real_train["FailureType"]
        .value_counts()
        .reindex(FAILURE_TYPES)
    )

    if len(real_train) != 243:
        raise ValueError(
            "Expected 243 original real training "
            f"records, but found {len(real_train)}."
        )

    # --------------------------------------------------------
    # RUN XGBOOST EXPERIMENTS
    # --------------------------------------------------------

    xgb_results = []

    experiments = [
        (
            "Original Baseline",
            real_train,
        ),
        (
            "SMOTENC 1000",
            train_1000,
        ),
        (
            "SMOTENC 5000",
            train_5000,
        ),
        (
            "SMOTENC 10000",
            train_10000,
        ),
    ]

    for (
        experiment_name,
        train_df,
    ) in experiments:

        result = evaluate_experiment(
            experiment_name=experiment_name,
            train_df=train_df,
            test_df=real_test,
        )

        xgb_results.append(
            result
        )

    # --------------------------------------------------------
    # SAVE XGBOOST RESULTS
    # --------------------------------------------------------

    xgb_results_df = pd.DataFrame(
        xgb_results
    )

    xgb_path = (
        RESULT_DIR
        / "xgboost_overall_comparison.csv"
    )

    xgb_results_df.to_csv(
        xgb_path,
        index=False,
    )

    # --------------------------------------------------------
    # COMPARE RANDOM FOREST VS XGBOOST
    # --------------------------------------------------------

    rf_results_df = create_rf_reference()

    final_comparison = pd.concat(
        [
            rf_results_df,
            xgb_results_df,
        ],
        ignore_index=True,
    )

    comparison_path = (
        RESULT_DIR
        / "random_forest_vs_xgboost.csv"
    )

    final_comparison.to_csv(
        comparison_path,
        index=False,
    )

    # --------------------------------------------------------
    # DISPLAY FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 90)
    print("XGBOOST V2 RESULTS")
    print("=" * 90)

    print(
        xgb_results_df[
            [
                "experiment",
                "training_records",
                "accuracy",
                "macro_f1",
                "weighted_f1",
            ]
        ].to_string(
            index=False
        )
    )

    print("\n" + "=" * 90)
    print("RANDOM FOREST VS XGBOOST")
    print("=" * 90)

    pivot = final_comparison.pivot(
        index="experiment",
        columns="model",
        values="macro_f1",
    )

    # Keep experiment order readable
    experiment_order = [
        "Original Baseline",
        "SMOTENC 1000",
        "SMOTENC 5000",
        "SMOTENC 10000",
    ]

    pivot = pivot.reindex(
        experiment_order
    )

    print(
        "\nMacro F1 comparison:\n"
    )

    print(
        pivot.to_string()
    )

    print("\nFiles saved to:")
    print(RESULT_DIR)

    print(
        "\nXGBoost multiclass comparison "
        "completed successfully."
    )


if __name__ == "__main__":
    main()