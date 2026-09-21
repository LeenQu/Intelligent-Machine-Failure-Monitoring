from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from xgboost import XGBClassifier

from imblearn.ensemble import (
    BalancedBaggingClassifier,
    EasyEnsembleClassifier,
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "final_system" / "data"

REAL_TRAIN_PATH = DATA_DIR / "real_train.csv"
BALANCED_TRAIN_PATH = DATA_DIR / "balanced_train_5000.csv"
EVALUATION_PATH = DATA_DIR / "real_evaluation.csv"

RESULT_DIR = (
    BASE_DIR
    / "final_system"
    / "results"
    / "model_comparison"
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

CATEGORICAL_COLS = ["Type"]

FAILURE_TYPES = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

LABEL_TO_ID = {
    "TWF": 0,
    "HDF": 1,
    "PWF": 2,
    "OSF": 3,
    "RNF": 4,
}


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 90)
print("FINAL SYSTEM - MULTICLASS MODEL COMPARISON")
print("=" * 90)

real_train_df = pd.read_csv(
    REAL_TRAIN_PATH
)

balanced_train_df = pd.read_csv(
    BALANCED_TRAIN_PATH
)

evaluation_df = pd.read_csv(
    EVALUATION_PATH
)


print(
    f"\nOriginal real training records: "
    f"{len(real_train_df)}"
)

print(
    f"Balanced training records: "
    f"{len(balanced_train_df)}"
)

print(
    f"Real evaluation records: "
    f"{len(evaluation_df)}"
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

    return {
        "XGBoost": XGBClassifier(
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
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "BalancedBagging": BalancedBaggingClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "EasyEnsemble": EasyEnsembleClassifier(
            n_estimators=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model_name,
    classifier,
    training_name,
    train_df,
    evaluation_df,
):

    print("\n" + "=" * 90)

    print(
        f"{model_name} | "
        f"{training_name}"
    )

    print("=" * 90)

    X_train = train_df[
        FEATURE_COLS
    ].copy()

    y_train_text = train_df[
        "FailureType"
    ].copy()

    X_eval = evaluation_df[
        FEATURE_COLS
    ].copy()

    y_eval_text = evaluation_df[
        "FailureType"
    ].copy()

    # XGBoost needs numeric target labels.
    if model_name == "XGBoost":

        y_train = y_train_text.map(
            LABEL_TO_ID
        )

        y_eval = y_eval_text.map(
            LABEL_TO_ID
        )

        evaluation_labels = list(
            range(5)
        )

        target_names = FAILURE_TYPES

    else:

        y_train = y_train_text
        y_eval = y_eval_text

        evaluation_labels = FAILURE_TYPES
        target_names = FAILURE_TYPES


    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                create_preprocessor(),
            ),
            (
                "classifier",
                classifier,
            ),
        ]
    )


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    pipeline.fit(
        X_train,
        y_train,
    )


    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    y_pred = pipeline.predict(
        X_eval
    )


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_eval,
        y_pred,
    )

    macro_precision = precision_score(
        y_eval,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y_eval,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        y_eval,
        y_pred,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_eval,
        y_pred,
        average="weighted",
        zero_division=0,
    )


    print(
        f"\nAccuracy        : "
        f"{accuracy:.6f}"
    )

    print(
        f"Macro Precision : "
        f"{macro_precision:.6f}"
    )

    print(
        f"Macro Recall    : "
        f"{macro_recall:.6f}"
    )

    print(
        f"Macro F1        : "
        f"{macro_f1:.6f}"
    )

    print(
        f"Weighted F1     : "
        f"{weighted_f1:.6f}"
    )


    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    print("\nPer-class results:")

    print(
        classification_report(
            y_eval,
            y_pred,
            labels=evaluation_labels,
            target_names=target_names,
            digits=4,
            zero_division=0,
        )
    )


    report = classification_report(
        y_eval,
        y_pred,
        labels=evaluation_labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_eval,
        y_pred,
        labels=evaluation_labels,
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

        metrics = report[
            failure_type
        ]

        per_class_rows.append(
            {
                "training_data": training_name,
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


    safe_training_name = (
        training_name
        .lower()
        .replace(" ", "_")
    )

    safe_model_name = (
        model_name
        .lower()
        .replace(" ", "_")
    )


    pd.DataFrame(
        per_class_rows
    ).to_csv(
        RESULT_DIR
        / (
            f"{safe_training_name}_"
            f"{safe_model_name}_per_class.csv"
        ),
        index=False,
    )


    cm_df.to_csv(
        RESULT_DIR
        / (
            f"{safe_training_name}_"
            f"{safe_model_name}_confusion_matrix.csv"
        )
    )


    return {
        "training_data": training_name,
        "model": model_name,
        "training_records": len(train_df),
        "evaluation_records": len(evaluation_df),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


# ============================================================
# RUN COMPARISON
# ============================================================

all_results = []


# ------------------------------------------------------------
# PART A
# ALL MODELS ON ORIGINAL REAL TRAINING DATA
# ------------------------------------------------------------

print("\n" + "#" * 90)
print("PART A - ORIGINAL REAL TRAINING DATA")
print("#" * 90)

for model_name, classifier in create_models().items():

    result = evaluate_model(
        model_name=model_name,
        classifier=classifier,
        training_name="Original Real",
        train_df=real_train_df,
        evaluation_df=evaluation_df,
    )

    all_results.append(
        result
    )


# ------------------------------------------------------------
# PART B
# ALL MODELS ON SMOTENC 5K BALANCED TRAINING DATA
# ------------------------------------------------------------

print("\n" + "#" * 90)
print("PART B - SMOTENC 5K BALANCED TRAINING DATA")
print("#" * 90)

for model_name, classifier in create_models().items():

    result = evaluate_model(
        model_name=model_name,
        classifier=classifier,
        training_name="SMOTENC 5K",
        train_df=balanced_train_df,
        evaluation_df=evaluation_df,
    )

    all_results.append(
        result
    )


# ============================================================
# FINAL RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    all_results
)

results_df = results_df.sort_values(
    by=[
        "macro_f1",
        "accuracy",
    ],
    ascending=False,
).reset_index(
    drop=True
)


results_path = (
    RESULT_DIR
    / "final_model_comparison.csv"
)

results_df.to_csv(
    results_path,
    index=False,
)


print("\n" + "=" * 90)
print("FINAL MODEL COMPARISON")
print("=" * 90)

print(
    results_df[
        [
            "training_data",
            "model",
            "training_records",
            "accuracy",
            "macro_f1",
            "weighted_f1",
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# BEST RESULT
# ============================================================

best = results_df.iloc[0]

print("\n" + "=" * 90)
print("HIGHEST MACRO F1 CONFIGURATION")
print("=" * 90)

print(
    f"\nModel         : "
    f"{best['model']}"
)

print(
    f"Training data : "
    f"{best['training_data']}"
)

print(
    f"Accuracy      : "
    f"{best['accuracy']:.4f}"
)

print(
    f"Macro F1      : "
    f"{best['macro_f1']:.4f}"
)

print(
    f"Weighted F1   : "
    f"{best['weighted_f1']:.4f}"
)


print(
    f"\nResults saved to:\n"
    f"{RESULT_DIR}"
)