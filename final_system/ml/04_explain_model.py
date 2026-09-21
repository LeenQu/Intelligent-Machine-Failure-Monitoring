from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "final_system"
    / "models"
    / "failure_diagnosis_xgboost.joblib"
)

EVALUATION_PATH = (
    BASE_DIR
    / "final_system"
    / "data"
    / "real_evaluation.csv"
)

RESULTS_DIR = (
    BASE_DIR
    / "final_system"
    / "results"
    / "shap"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


ORIGINAL_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


# ============================================================
# 1. LOAD SAVED FINAL MODEL
# ============================================================

print("=" * 80)
print("FINAL SYSTEM - SHAP EXPLAINABILITY")
print("=" * 80)


bundle = joblib.load(
    MODEL_PATH
)

pipeline = bundle[
    "pipeline"
]

id_to_label = bundle[
    "id_to_label"
]

failure_types = bundle[
    "failure_types"
]


preprocessor = pipeline.named_steps[
    "preprocessor"
]

classifier = pipeline.named_steps[
    "classifier"
]


print(
    "\n✓ Final model loaded successfully."
)

print(
    f"Failure types: {failure_types}"
)


# ============================================================
# 2. LOAD REAL EVALUATION DATA
# ============================================================

evaluation_df = pd.read_csv(
    EVALUATION_PATH
)

X_evaluation = evaluation_df[
    ORIGINAL_FEATURES
].copy()

y_evaluation = evaluation_df[
    "FailureType"
].copy()


print(
    f"\nReal evaluation records: "
    f"{len(X_evaluation)}"
)


# ============================================================
# 3. TRANSFORM FEATURES USING SAVED PREPROCESSOR
# ============================================================

X_transformed = preprocessor.transform(
    X_evaluation
)


transformed_feature_names = (
    preprocessor.get_feature_names_out()
)


# Remove sklearn transformer prefixes.
#
# Example:
#
# numeric__Torque [Nm]
# becomes:
# Torque [Nm]
#
# categorical__Type_H
# becomes:
# Type_H

clean_feature_names = []

for name in transformed_feature_names:

    if "__" in name:

        name = name.split(
            "__",
            1,
        )[1]

    clean_feature_names.append(
        name
    )


print(
    "\nTransformed model features:"
)

for feature in clean_feature_names:

    print(
        f"- {feature}"
    )


# ============================================================
# 4. CREATE SHAP-SAFE INTERNAL FEATURE NAMES
# ============================================================

# XGBoost DMatrix does not allow feature names containing
# characters such as [, ] or <.
#
# We therefore keep readable feature names for reporting
# and use safe names internally when SHAP calls XGBoost.

safe_feature_names = []


for index, feature in enumerate(
    clean_feature_names
):

    safe_name = (
        feature
        .replace("[", "")
        .replace("]", "")
        .replace("<", "")
        .replace(">", "")
        .replace(" ", "_")
        .replace("/", "_")
    )

    safe_name = (
        f"f{index}_{safe_name}"
    )

    safe_feature_names.append(
        safe_name
    )


X_transformed_df = pd.DataFrame(
    X_transformed,
    columns=safe_feature_names,
)


print(
    "\nSHAP-safe internal feature names:"
)


for original, safe in zip(
    clean_feature_names,
    safe_feature_names,
):

    print(
        f"- {original} -> {safe}"
    )


# ============================================================
# 5. CREATE SHAP EXPLAINER
# ============================================================

print("\n" + "=" * 80)
print("CALCULATING SHAP VALUES")
print("=" * 80)


explainer = shap.TreeExplainer(
    classifier
)


shap_values = explainer(
    X_transformed_df
)


print(
    "\n✓ SHAP values calculated successfully."
)

print(
    f"SHAP values shape: "
    f"{shap_values.values.shape}"
)


# ============================================================
# 6. NORMALIZE MULTICLASS SHAP SHAPE
# ============================================================

values = shap_values.values


if values.ndim != 3:

    raise RuntimeError(
        "Unexpected SHAP output shape. "
        f"Received: {values.shape}"
    )


number_of_features = len(
    clean_feature_names
)

number_of_classes = len(
    failure_types
)


# Expected modern SHAP format:
#
# (samples, features, classes)
#
# Example:
# (81, 8, 5)

if (
    values.shape[1]
    == number_of_features
    and values.shape[2]
    == number_of_classes
):

    shap_3d = values


# Alternative possible format:
#
# (samples, classes, features)

elif (
    values.shape[1]
    == number_of_classes
    and values.shape[2]
    == number_of_features
):

    shap_3d = np.transpose(
        values,
        (
            0,
            2,
            1,
        ),
    )


else:

    raise RuntimeError(
        "Could not determine multiclass "
        "SHAP dimensions. "
        f"Received shape: {values.shape}"
    )


print(
    f"Normalized SHAP shape: "
    f"{shap_3d.shape}"
)


# ============================================================
# 7. MAP TRANSFORMED FEATURES TO ORIGINAL FEATURES
# ============================================================

# One-Hot Encoding creates:
#
# Type_H
# Type_L
# Type_M
#
# In the final reports, these are aggregated back into:
#
# Type


def get_original_feature(
    transformed_feature_name,
):

    if transformed_feature_name.startswith(
        "Type_"
    ):

        return "Type"

    return transformed_feature_name


feature_mapping = {
    feature: get_original_feature(
        feature
    )
    for feature in clean_feature_names
}


print(
    "\nFeature aggregation mapping:"
)


for transformed, original in (
    feature_mapping.items()
):

    print(
        f"{transformed} -> {original}"
    )


# ============================================================
# 8. GLOBAL SHAP IMPORTANCE
# ============================================================

# Global importance is the mean absolute SHAP contribution
# across:
#
# - all real evaluation samples
# - all five failure classes

global_transformed_importance = (
    np.abs(
        shap_3d
    )
    .mean(
        axis=(
            0,
            2,
        )
    )
)


global_transformed_df = pd.DataFrame(
    {
        "TransformedFeature":
            clean_feature_names,

        "MeanAbsSHAP":
            global_transformed_importance,
    }
)


global_transformed_df[
    "OriginalFeature"
] = global_transformed_df[
    "TransformedFeature"
].map(
    feature_mapping
)


# Aggregate Type_H / Type_L / Type_M
# into the original Type feature.

global_original_df = (
    global_transformed_df
    .groupby(
        "OriginalFeature",
        as_index=False,
    )["MeanAbsSHAP"]
    .sum()
)


global_original_df = (
    global_original_df
    .sort_values(
        "MeanAbsSHAP",
        ascending=False,
    )
    .reset_index(
        drop=True
    )
)


global_original_df[
    "Rank"
] = range(
    1,
    len(
        global_original_df
    ) + 1,
)


global_original_df = (
    global_original_df[
        [
            "Rank",
            "OriginalFeature",
            "MeanAbsSHAP",
        ]
    ]
)


print("\n" + "=" * 80)
print("GLOBAL FEATURE IMPORTANCE")
print("=" * 80)


print(
    global_original_df.to_string(
        index=False
    )
)


# ============================================================
# 9. SAVE GLOBAL IMPORTANCE
# ============================================================

global_original_path = (
    RESULTS_DIR
    / "global_feature_importance.csv"
)


global_original_df.to_csv(
    global_original_path,
    index=False,
)


global_transformed_path = (
    RESULTS_DIR
    / "global_transformed_feature_importance.csv"
)


global_transformed_df.to_csv(
    global_transformed_path,
    index=False,
)


# ============================================================
# 10. CLASS-SPECIFIC GLOBAL IMPORTANCE
# ============================================================

class_rows = []


for class_id in range(
    number_of_classes
):

    class_name = id_to_label[
        class_id
    ]


    class_importance = (
        np.abs(
            shap_3d[
                :,
                :,
                class_id,
            ]
        )
        .mean(
            axis=0
        )
    )


    temp_df = pd.DataFrame(
        {
            "TransformedFeature":
                clean_feature_names,

            "MeanAbsSHAP":
                class_importance,
        }
    )


    temp_df[
        "OriginalFeature"
    ] = temp_df[
        "TransformedFeature"
    ].map(
        feature_mapping
    )


    aggregated = (
        temp_df
        .groupby(
            "OriginalFeature",
            as_index=False,
        )["MeanAbsSHAP"]
        .sum()
        .sort_values(
            "MeanAbsSHAP",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )


    for rank, row in enumerate(
        aggregated.itertuples(
            index=False
        ),
        start=1,
    ):

        class_rows.append(
            {
                "FailureType":
                    class_name,

                "Rank":
                    rank,

                "Feature":
                    row.OriginalFeature,

                "MeanAbsSHAP":
                    row.MeanAbsSHAP,
            }
        )


class_importance_df = pd.DataFrame(
    class_rows
)


class_importance_path = (
    RESULTS_DIR
    / "class_feature_importance.csv"
)


class_importance_df.to_csv(
    class_importance_path,
    index=False,
)


# ============================================================
# 11. DISPLAY TOP FEATURES FOR EACH FAILURE TYPE
# ============================================================

print("\n" + "=" * 80)
print("TOP FEATURES BY FAILURE TYPE")
print("=" * 80)


for class_id in range(
    number_of_classes
):

    class_name = id_to_label[
        class_id
    ]

    print(
        f"\n{class_name}:"
    )


    top_features = (
        class_importance_df[
            class_importance_df[
                "FailureType"
            ]
            == class_name
        ]
        .head(3)
    )


    for row in top_features.itertuples(
        index=False
    ):

        print(
            f"  {row.Rank}. "
            f"{row.Feature} "
            f"({row.MeanAbsSHAP:.6f})"
        )


# ============================================================
# 12. CREATE LOCAL EXPLANATIONS
# ============================================================

print("\n" + "=" * 80)
print("CREATING LOCAL EXPLANATIONS")
print("=" * 80)


predicted_ids = (
    pipeline.predict(
        X_evaluation
    )
    .astype(int)
)


predicted_probabilities = (
    pipeline.predict_proba(
        X_evaluation
    )
)


local_rows = []


for sample_index in range(
    len(
        X_evaluation
    )
):

    predicted_id = int(
        predicted_ids[
            sample_index
        ]
    )


    predicted_label = id_to_label[
        predicted_id
    ]


    confidence = float(
        predicted_probabilities[
            sample_index,
            predicted_id,
        ]
    )


    # SHAP values for the class predicted
    # for this specific sample.

    sample_shap = shap_3d[
        sample_index,
        :,
        predicted_id,
    ]


    transformed_local_df = pd.DataFrame(
        {
            "TransformedFeature":
                clean_feature_names,

            "SHAPValue":
                sample_shap,
        }
    )


    transformed_local_df[
        "OriginalFeature"
    ] = transformed_local_df[
        "TransformedFeature"
    ].map(
        feature_mapping
    )


    # Aggregate the One-Hot encoded Type columns
    # back into one Type contribution.

    original_local_df = (
        transformed_local_df
        .groupby(
            "OriginalFeature",
            as_index=False,
        )["SHAPValue"]
        .sum()
    )


    original_local_df[
        "AbsoluteSHAP"
    ] = np.abs(
        original_local_df[
            "SHAPValue"
        ]
    )


    original_local_df = (
        original_local_df
        .sort_values(
            "AbsoluteSHAP",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )


    for rank, row in enumerate(
        original_local_df.itertuples(
            index=False
        ),
        start=1,
    ):

        local_rows.append(
            {
                "SampleIndex":
                    sample_index,

                "ActualFailureType":
                    y_evaluation.iloc[
                        sample_index
                    ],

                "PredictedFailureType":
                    predicted_label,

                "Confidence":
                    confidence,

                "Rank":
                    rank,

                "Feature":
                    row.OriginalFeature,

                "SHAPValue":
                    row.SHAPValue,

                "AbsoluteSHAP":
                    row.AbsoluteSHAP,
            }
        )


local_explanations_df = pd.DataFrame(
    local_rows
)


local_path = (
    RESULTS_DIR
    / "local_explanations.csv"
)


local_explanations_df.to_csv(
    local_path,
    index=False,
)


print(
    "\n✓ Local explanations created "
    "for all evaluation records."
)


# ============================================================
# 13. DISPLAY ONE LOCAL EXPLANATION EXAMPLE
# ============================================================

example_index = 0


example_prediction_id = int(
    predicted_ids[
        example_index
    ]
)


example_prediction = id_to_label[
    example_prediction_id
]


example_confidence = float(
    predicted_probabilities[
        example_index,
        example_prediction_id,
    ]
)


example_explanation = (
    local_explanations_df[
        local_explanations_df[
            "SampleIndex"
        ]
        == example_index
    ]
    .head(3)
)


print("\n" + "=" * 80)
print("LOCAL EXPLANATION EXAMPLE")
print("=" * 80)


print(
    f"\nSample index: "
    f"{example_index}"
)

print(
    f"Actual failure type: "
    f"{y_evaluation.iloc[example_index]}"
)

print(
    f"Predicted failure type: "
    f"{example_prediction}"
)

print(
    f"Confidence: "
    f"{example_confidence:.4f}"
)


print(
    "\nTop contributing features:"
)


for row in example_explanation.itertuples(
    index=False
):

    if row.SHAPValue > 0:

        direction = (
            "supports predicted class"
        )

    elif row.SHAPValue < 0:

        direction = (
            "reduces predicted class"
        )

    else:

        direction = (
            "neutral contribution"
        )


    print(
        f"{row.Rank}. "
        f"{row.Feature} "
        f"| SHAP = "
        f"{row.SHAPValue:.6f} "
        f"| {direction}"
    )


# ============================================================
# 14. CREATE SHAP VISUALIZATIONS
# ============================================================

print("\n" + "=" * 80)
print("CREATING SHAP VISUALIZATIONS")
print("=" * 80)


# ------------------------------------------------------------
# PLOT 1: GLOBAL FEATURE IMPORTANCE
# ------------------------------------------------------------

# Sort ascending so that the most important feature appears
# at the top of the horizontal bar chart.

global_plot_df = (
    global_original_df
    .sort_values(
        "MeanAbsSHAP",
        ascending=True,
    )
)


plt.figure(
    figsize=(
        10,
        6,
    )
)


plt.barh(
    global_plot_df[
        "OriginalFeature"
    ],
    global_plot_df[
        "MeanAbsSHAP"
    ],
)


plt.xlabel(
    "Mean Absolute SHAP Value"
)

plt.ylabel(
    "Feature"
)

plt.title(
    "Global SHAP Feature Importance"
)

plt.tight_layout()


global_plot_path = (
    RESULTS_DIR
    / "shap_global_feature_importance.png"
)


plt.savefig(
    global_plot_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close()


print(
    f"✓ Global SHAP plot saved: "
    f"{global_plot_path.name}"
)


# ------------------------------------------------------------
# PLOT 2: FEATURE IMPORTANCE BY FAILURE TYPE
# ------------------------------------------------------------

# Convert the class-specific table into a matrix:
#
# rows    = features
# columns = TWF / HDF / PWF / OSF / RNF
#
# This makes it easier to compare which features are most
# influential for each failure type.

class_plot_df = (
    class_importance_df
    .pivot(
        index="Feature",
        columns="FailureType",
        values="MeanAbsSHAP",
    )
)


# Keep the same failure-class order used by the model.

class_plot_df = class_plot_df[
    failure_types
]


class_plot_df.plot(
    kind="bar",
    figsize=(
        12,
        7,
    ),
)


plt.xlabel(
    "Feature"
)

plt.ylabel(
    "Mean Absolute SHAP Value"
)

plt.title(
    "SHAP Feature Importance by Failure Type"
)


plt.xticks(
    rotation=35,
    ha="right",
)


plt.legend(
    title="Failure Type"
)


plt.tight_layout()


class_plot_path = (
    RESULTS_DIR
    / "shap_feature_importance_by_failure_type.png"
)


plt.savefig(
    class_plot_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close()


print(
    f"✓ Failure-type SHAP plot saved: "
    f"{class_plot_path.name}"
)


print(
    "\n✓ SHAP visualizations created successfully."
)


# ============================================================
# 15. VERIFY OUTPUT FILES
# ============================================================

expected_files = [
    global_original_path,
    global_transformed_path,
    class_importance_path,
    local_path,
    global_plot_path,
    class_plot_path,
]


print("\n" + "=" * 80)
print("OUTPUT VERIFICATION")
print("=" * 80)


for output_file in expected_files:

    if not output_file.exists():

        raise RuntimeError(
            f"Expected SHAP result "
            f"was not created: "
            f"{output_file}"
        )

    print(
        f"✓ {output_file.name}"
    )


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("SHAP EXPLAINABILITY COMPLETED")
print("=" * 80)


print(
    f"\nGlobal feature importance:\n"
    f"{global_original_path}"
)


print(
    f"\nTransformed feature importance:\n"
    f"{global_transformed_path}"
)


print(
    f"\nClass-specific importance:\n"
    f"{class_importance_path}"
)


print(
    f"\nLocal explanations:\n"
    f"{local_path}"
)


print(
    f"\nGlobal SHAP plot:\n"
    f"{global_plot_path}"
)


print(
    f"\nFailure-type SHAP plot:\n"
    f"{class_plot_path}"
)


print(
    "\n✓ Global explanation complete."
)

print(
    "✓ Class-specific explanation complete."
)

print(
    "✓ Local explanation complete."
)

print(
    "✓ SHAP visualizations complete."
)

print(
    "✓ Product Type categories aggregated "
    "back into the original Type feature."
)

print(
    "✓ Original human-readable feature "
    "names preserved in final results."
)


print(
    "\nThe final XGBoost diagnosis model "
    "now supports SHAP-based explainability "
    "and visualization."
)