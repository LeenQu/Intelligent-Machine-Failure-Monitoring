from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

from imblearn.ensemble import (
    EasyEnsembleClassifier,
    RUSBoostClassifier,
    BalancedBaggingClassifier,
    BalancedRandomForestClassifier,
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"

RESULT_DIR = (
    BASE_DIR
    / "results"
    / "original_ensemble_methods"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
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


# ============================================================
# LOAD ORIGINAL AI4I DATA
# ============================================================

def load_original_data():

    print("=" * 90)
    print("ORIGINAL AI4I - IMBALANCED ENSEMBLE COMPARISON")
    print("=" * 90)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print(f"\nOriginal dataset shape: {df.shape}")

    # --------------------------------------------------------
    # Keep only records with exactly ONE failure type.
    # This matches our multiclass POC setup.
    # --------------------------------------------------------

    df["flag_sum"] = (
        df[FAILURE_TYPES]
        .sum(axis=1)
    )

    single_failure_df = (
        df[df["flag_sum"] == 1]
        .copy()
    )

    single_failure_df["FailureType"] = (
        single_failure_df[FAILURE_TYPES]
        .idxmax(axis=1)
    )

    print(
        f"Single-failure original records: "
        f"{len(single_failure_df)}"
    )

    print("\nOriginal class counts:")

    print(
        single_failure_df["FailureType"]
        .value_counts()
        .reindex(FAILURE_TYPES)
    )

    return single_failure_df


# ============================================================
# SAME REAL SPLIT AS V2
# ============================================================

def split_original_data(df):

    X = df[FEATURE_COLS].copy()
    y = df["FailureType"].copy()

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.25,
            stratify=y,
            random_state=RANDOM_STATE,
        )
    )

    print("\n" + "=" * 90)
    print("REAL DATA SPLIT")
    print("=" * 90)

    print(
        f"\nTraining records: {len(X_train)}"
    )

    print(
        f"Evaluation records: {len(X_test)}"
    )

    print("\nTraining class counts:")

    print(
        y_train
        .value_counts()
        .reindex(FAILURE_TYPES)
    )

    print("\nEvaluation class counts:")

    print(
        y_test
        .value_counts()
        .reindex(FAILURE_TYPES)
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
    )


# ============================================================
# PREPROCESSOR
# ============================================================

def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                NUMERIC_COLS,
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_COLS,
            ),
        ]
    )


# ============================================================
# MODELS
# ============================================================

def create_models():

    models = {
        "EasyEnsemble": (
            EasyEnsembleClassifier(
                n_estimators=10,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),

        "RUSBoost": (
            RUSBoostClassifier(
                n_estimators=100,
                learning_rate=0.1,
                random_state=RANDOM_STATE,
            )
        ),

        "BalancedBagging": (
            BalancedBaggingClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),

        "BalancedRandomForest": (
            BalancedRandomForestClassifier(
                n_estimators=300,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
    }

    return models


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    model_name,
    classifier,
    X_train,
    X_test,
    y_train,
    y_test,
):

    print("\n" + "=" * 90)
    print(f"EVALUATING: {model_name}")
    print("=" * 90)

    preprocessor = create_preprocessor()

    pipeline = Pipeline(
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

    pipeline.fit(
        X_train,
        y_train,
    )

    y_pred = pipeline.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        y_pred,
    )

    macro_precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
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
        f"Accuracy        : {accuracy:.4f}"
    )

    print(
        f"Macro Precision : {macro_precision:.4f}"
    )

    print(
        f"Macro Recall    : {macro_recall:.4f}"
    )

    print(
        f"Macro F1        : {macro_f1:.4f}"
    )

    print(
        f"Weighted F1     : {weighted_f1:.4f}"
    )

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    print("\nPer-class results:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=FAILURE_TYPES,
            target_names=FAILURE_TYPES,
            digits=4,
            zero_division=0,
        )
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=FAILURE_TYPES,
        target_names=FAILURE_TYPES,
        output_dict=True,
        zero_division=0,
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # SAVE PER-CLASS RESULTS
    # --------------------------------------------------------

    per_class_rows = []

    for failure_type in FAILURE_TYPES:

        metrics = report[failure_type]

        per_class_rows.append(
            {
                "model": model_name,
                "failure_type": failure_type,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1-score"],
                "support": int(
                    metrics["support"]
                ),
            }
        )

    per_class_df = pd.DataFrame(
        per_class_rows
    )

    safe_name = (
        model_name
        .lower()
        .replace(" ", "_")
    )

    per_class_df.to_csv(
        RESULT_DIR
        / f"{safe_name}_per_class.csv",
        index=False,
    )

    cm_df.to_csv(
        RESULT_DIR
        / f"{safe_name}_confusion_matrix.csv"
    )

    return {
        "model": model_name,
        "training_records": len(X_train),
        "evaluation_records": len(X_test),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_original_data()

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = split_original_data(df)

    models = create_models()

    all_results = []

    for model_name, classifier in models.items():

        result = evaluate_model(
            model_name=model_name,
            classifier=classifier,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
        )

        all_results.append(result)

    # ========================================================
    # ADD XGBOOST ORIGINAL BASELINE FOR REFERENCE
    # ========================================================

    xgboost_baseline = {
        "model": "XGBoost Original Baseline",
        "training_records": 243,
        "evaluation_records": 81,
        "accuracy": 0.888889,
        "macro_precision": 0.7227,
        "macro_recall": 0.7579,
        "macro_f1": 0.734972,
        "weighted_f1": 0.859361,
    }

    all_results.append(
        xgboost_baseline
    )

    # ========================================================
    # FINAL COMPARISON
    # ========================================================

    results_df = pd.DataFrame(
        all_results
    )

    results_df = results_df.sort_values(
        by="macro_f1",
        ascending=False,
    )

    output_path = (
        RESULT_DIR
        / "original_ensemble_comparison.csv"
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    print("\n" + "=" * 90)
    print("FINAL COMPARISON - ORIGINAL DATA ONLY")
    print("=" * 90)

    print(
        results_df[
            [
                "model",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
            ]
        ].to_string(
            index=False
        )
    )

    print("\nImportant:")
    print(
        "- No SMOTENC was used."
    )
    print(
        "- No synthetic 1K/5K/10K dataset was used."
    )
    print(
        "- Training = 243 original records."
    )
    print(
        "- Evaluation = 81 original records."
    )
    print(
        "- Same split/random_state=42 as POC V2."
    )

    print(
        f"\nResults saved to:\n{RESULT_DIR}"
    )


if __name__ == "__main__":
    main()