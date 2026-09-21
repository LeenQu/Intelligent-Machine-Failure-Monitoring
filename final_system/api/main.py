from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import shap

from fastapi import FastAPI
from pydantic import BaseModel, Field


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "final_system"
    / "models"
    / "failure_diagnosis_xgboost.joblib"
)


# ============================================================
# LOAD FINAL MODEL
# ============================================================

model_bundle = joblib.load(MODEL_PATH)

pipeline = model_bundle["pipeline"]
id_to_label = model_bundle["id_to_label"]
failure_types = model_bundle["failure_types"]

preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["classifier"]


# ============================================================
# PREPARE SHAP EXPLAINER
# ============================================================

explainer = shap.TreeExplainer(classifier)


# Get transformed feature names from the saved preprocessor.

transformed_feature_names = (
    preprocessor.get_feature_names_out()
)


clean_feature_names = []

for name in transformed_feature_names:

    if "__" in name:
        name = name.split("__", 1)[1]

    clean_feature_names.append(name)


# XGBoost does not accept some characters such as [, ] and <
# in feature names when SHAP internally creates a DMatrix.
#
# Therefore, safe internal names are used for SHAP.

safe_feature_names = []

for index, feature in enumerate(clean_feature_names):

    safe_name = (
        feature
        .replace("[", "")
        .replace("]", "")
        .replace("<", "")
        .replace(">", "")
        .replace(" ", "_")
        .replace("/", "_")
    )

    safe_name = f"f{index}_{safe_name}"

    safe_feature_names.append(safe_name)


# Map transformed features back to the six original inputs.
#
# Type_H / Type_L / Type_M
# are aggregated back into Type.

def get_original_feature(feature_name):

    if feature_name.startswith("Type_"):
        return "Type"

    return feature_name


feature_mapping = {
    feature: get_original_feature(feature)
    for feature in clean_feature_names
}


# ============================================================
# CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Intelligent Machine Failure Monitoring API",
    description=(
        "Backend API for the Intelligent Machine Failure "
        "Monitoring and Health Assessment System."
    ),
    version="1.0.0",
)


# ============================================================
# INPUT SCHEMA
# ============================================================

class MachineReading(BaseModel):

    machine_id: str = Field(
        ...,
        examples=["M-001"],
    )

    source: str = Field(
        default="local_simulator",
        examples=["local_simulator"],
    )

    product_type: Literal["L", "M", "H"]

    air_temperature: float

    process_temperature: float

    rotational_speed: float

    torque: float

    tool_wear: float


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "system": (
            "Intelligent Machine Failure "
            "Monitoring System"
        ),
        "status": "running",
        "version": "1.0.0",
    }


# ============================================================
# HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "api": "online",
        "model_loaded": True,
        "shap_loaded": True,
        "failure_types": failure_types,
    }


# ============================================================
# PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
def predict_failure(reading: MachineReading):

    # --------------------------------------------------------
    # 1. CREATE MODEL INPUT
    # --------------------------------------------------------

    input_df = pd.DataFrame(
        [
            {
                "Type":
                    reading.product_type,

                "Air temperature [K]":
                    reading.air_temperature,

                "Process temperature [K]":
                    reading.process_temperature,

                "Rotational speed [rpm]":
                    reading.rotational_speed,

                "Torque [Nm]":
                    reading.torque,

                "Tool wear [min]":
                    reading.tool_wear,
            }
        ]
    )


    # --------------------------------------------------------
    # 2. MODEL PREDICTION
    # --------------------------------------------------------

    predicted_id = int(
        pipeline.predict(input_df)[0]
    )


    probabilities = (
        pipeline.predict_proba(input_df)[0]
    )


    predicted_failure_type = (
        id_to_label[predicted_id]
    )


    confidence = float(
        probabilities[predicted_id]
    )


    # --------------------------------------------------------
    # 3. CLASS PROBABILITIES
    # --------------------------------------------------------

    class_probabilities = {}


    for class_id, probability in enumerate(
        probabilities
    ):

        class_name = id_to_label[class_id]

        class_probabilities[class_name] = round(
            float(probability),
            6,
        )


    # --------------------------------------------------------
    # 4. TRANSFORM INPUT FOR SHAP
    # --------------------------------------------------------

    transformed_input = (
        preprocessor.transform(input_df)
    )


    transformed_input_df = pd.DataFrame(
        transformed_input,
        columns=safe_feature_names,
    )


    # --------------------------------------------------------
    # 5. CALCULATE SHAP VALUES
    # --------------------------------------------------------

    shap_result = explainer(
        transformed_input_df
    )


    shap_values = shap_result.values


    # Expected shape:
    #
    # (1 sample, 8 transformed features, 5 classes)

    if shap_values.ndim != 3:

        raise RuntimeError(
            "Unexpected SHAP output shape: "
            f"{shap_values.shape}"
        )


    number_of_features = len(
        clean_feature_names
    )

    number_of_classes = len(
        failure_types
    )


    # Modern SHAP format:
    # (samples, features, classes)

    if (
        shap_values.shape[1]
        == number_of_features
        and shap_values.shape[2]
        == number_of_classes
    ):

        shap_3d = shap_values


    # Alternative format:
    # (samples, classes, features)

    elif (
        shap_values.shape[1]
        == number_of_classes
        and shap_values.shape[2]
        == number_of_features
    ):

        shap_3d = np.transpose(
            shap_values,
            (0, 2, 1),
        )


    else:

        raise RuntimeError(
            "Could not determine SHAP dimensions. "
            f"Received: {shap_values.shape}"
        )


    # --------------------------------------------------------
    # 6. GET SHAP VALUES FOR PREDICTED CLASS
    # --------------------------------------------------------

    predicted_class_shap = shap_3d[
        0,
        :,
        predicted_id,
    ]


    transformed_explanation_df = pd.DataFrame(
        {
            "TransformedFeature":
                clean_feature_names,

            "SHAPValue":
                predicted_class_shap,
        }
    )


    transformed_explanation_df[
        "Feature"
    ] = transformed_explanation_df[
        "TransformedFeature"
    ].map(feature_mapping)


    # --------------------------------------------------------
    # 7. AGGREGATE TYPE_H / TYPE_L / TYPE_M
    # --------------------------------------------------------

    explanation_df = (
        transformed_explanation_df
        .groupby(
            "Feature",
            as_index=False,
        )["SHAPValue"]
        .sum()
    )


    explanation_df["AbsoluteSHAP"] = (
        explanation_df["SHAPValue"].abs()
    )


    explanation_df = (
        explanation_df
        .sort_values(
            "AbsoluteSHAP",
            ascending=False,
        )
        .reset_index(drop=True)
    )


    # --------------------------------------------------------
    # 8. GET TOP 3 LOCAL EXPLANATIONS
    # --------------------------------------------------------

    top_explanations = []


    for row in explanation_df.head(3).itertuples(
        index=False
    ):

        shap_value = float(
            row.SHAPValue
        )


        if shap_value > 0:

            direction = (
                "supports_prediction"
            )

        elif shap_value < 0:

            direction = (
                "reduces_prediction"
            )

        else:

            direction = (
                "neutral"
            )


        top_explanations.append(
            {
                "feature":
                    row.Feature,

                "shap_value":
                    round(
                        shap_value,
                        6,
                    ),

                "direction":
                    direction,
            }
        )


    # --------------------------------------------------------
    # 9. RETURN FINAL API RESPONSE
    # --------------------------------------------------------

    return {
        "machine_id":
            reading.machine_id,

        "source":
            reading.source,

        "predicted_failure_type":
            predicted_failure_type,

        "confidence":
            round(
                confidence,
                6,
            ),

        "class_probabilities":
            class_probabilities,

        "top_explanations":
            top_explanations,
    }