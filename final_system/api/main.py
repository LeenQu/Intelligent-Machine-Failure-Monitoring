from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import shap

from fastapi import FastAPI
from pydantic import BaseModel, Field

from final_system.database.db import (
    save_sensor_reading,
    save_prediction,
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

FAILURE_DETECTOR_PATH = (
    BASE_DIR
    / "final_system"
    / "models"
    / "machine_failure_xgboost.joblib"
)

FAILURE_DIAGNOSIS_PATH = (
    BASE_DIR
    / "final_system"
    / "models"
    / "failure_diagnosis_xgboost.joblib"
)


# ============================================================
# LOAD STAGE 1
# MACHINE FAILURE DETECTOR
# ============================================================

failure_detector_bundle = joblib.load(
    FAILURE_DETECTOR_PATH
)

failure_detector = failure_detector_bundle[
    "pipeline"
]

failure_threshold = float(
    failure_detector_bundle["threshold"]
)


# ============================================================
# LOAD STAGE 2
# FAILURE TYPE DIAGNOSIS MODEL
# ============================================================

diagnosis_bundle = joblib.load(
    FAILURE_DIAGNOSIS_PATH
)

diagnosis_pipeline = diagnosis_bundle[
    "pipeline"
]

id_to_label = diagnosis_bundle[
    "id_to_label"
]

failure_types = diagnosis_bundle[
    "failure_types"
]

diagnosis_preprocessor = (
    diagnosis_pipeline.named_steps[
        "preprocessor"
    ]
)

diagnosis_classifier = (
    diagnosis_pipeline.named_steps[
        "classifier"
    ]
)


# ============================================================
# PREPARE SHAP EXPLAINER
# STAGE 2 ONLY
# ============================================================

explainer = shap.TreeExplainer(
    diagnosis_classifier
)

transformed_feature_names = (
    diagnosis_preprocessor
    .get_feature_names_out()
)

clean_feature_names = []

for name in transformed_feature_names:

    if "__" in name:
        name = name.split("__", 1)[1]

    clean_feature_names.append(name)


# XGBoost does not accept some special characters
# when SHAP internally creates a DMatrix.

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


# Map transformed Type columns back to
# the original Type input.

def get_original_feature(
    feature_name
):

    if feature_name.startswith(
        "Type_"
    ):
        return "Type"

    return feature_name


feature_mapping = {
    feature:
        get_original_feature(
            feature
        )
    for feature in clean_feature_names
}


# ============================================================
# CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title=(
        "Intelligent Machine Failure "
        "Monitoring API"
    ),
    description=(
        "Two-stage backend API for machine "
        "failure detection, failure diagnosis, "
        "SHAP explainability, risk assessment, "
        "and database storage."
    ),
    version="2.1.0",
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

    product_type: Literal[
        "L",
        "M",
        "H",
    ]

    air_temperature: float

    process_temperature: float

    rotational_speed: float

    torque: float

    tool_wear: float


# ============================================================
# RISK LEVEL
# ============================================================
## old version of risk level calculation
# def calculate_risk_level(
#     rotational_speed,
#     torque,
#     tool_wear,
# ):

#     if (
#         torque > 60
#         or tool_wear > 200
#         or rotational_speed < 1300
#     ):
#         return "HIGH"

#     if torque >= 45:
#         return "MEDIUM"

#     return "LOW"

## new version of risk level calculation
def calculate_risk_level(
    rotational_speed,
    torque,
    tool_wear,
    air_temperature,
    process_temperature,
):
    temp_diff = process_temperature - air_temperature

    # HIGH RISK
    if (
        torque > 60
        or tool_wear > 240
        or (
            rotational_speed < 1380
            and temp_diff < 8.6
        )
    ):
        return "HIGH"

    # MEDIUM RISK
    elif (
        torque >= 40
        or (tool_wear > 200 and tool_wear <= 240)
    ):
        return "MEDIUM"

    # LOW RISK
    else:
        return "LOW"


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
        "version": "2.1.0",
        "architecture": (
            "Two-stage failure detection "
            "and diagnosis"
        ),
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "api": "online",

        "stage_1": {
            "model_loaded": True,
            "task": (
                "Normal vs Failure"
            ),
            "threshold":
                failure_threshold,
        },

        "stage_2": {
            "model_loaded": True,
            "task": (
                "Failure Type Diagnosis"
            ),
            "failure_types":
                failure_types,
            "shap_loaded":
                True,
        },

        "database": {
            "integration":
                True,
        },

        "risk_assessment": {
            "enabled":
                True,
        },
    }


# ============================================================
# PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
def predict_failure(
    reading: MachineReading
):

    # --------------------------------------------------------
    # 1. CREATE INPUT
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
    # 2. CALCULATE RISK LEVEL
    # --------------------------------------------------------

# old version of risk level calculation
    # risk_level = calculate_risk_level(
    #     rotational_speed=
    #         reading.rotational_speed,
    #     torque=
    #         reading.torque,
    #     tool_wear=
    #         reading.tool_wear,
    # )

# new version of risk level calculation
    risk_level = calculate_risk_level(
        rotational_speed=
            reading.rotational_speed,
        torque=
            reading.torque,
        tool_wear=
            reading.tool_wear,
        air_temperature=
            reading.air_temperature,
        process_temperature=
            reading.process_temperature,
    )
        # --------------------------------------------------------
    # 3. SAVE SENSOR READING
    # --------------------------------------------------------

    sensor_reading_id = save_sensor_reading(
        machine_id=
            reading.machine_id,

        source=
            reading.source,

        product_type=
            reading.product_type,

        air_temperature=
            reading.air_temperature,

        process_temperature=
            reading.process_temperature,

        rotational_speed=
            reading.rotational_speed,

        torque=
            reading.torque,

        tool_wear=
            reading.tool_wear,
    )


    # ========================================================
    # STAGE 1
    # MACHINE FAILURE DETECTION
    # ========================================================

    failure_probability = float(
        failure_detector
        .predict_proba(
            input_df
        )[0, 1]
    )

    machine_failure_detected = (
        failure_probability
        >= failure_threshold
    )


    # --------------------------------------------------------
    # NORMAL MACHINE
    #
    # Stop here.
    # Stage 2 must NOT classify a normal machine
    # as one of the five failure types.
    # --------------------------------------------------------

    if not machine_failure_detected:

        prediction_id = save_prediction(
            sensor_reading_id=
                sensor_reading_id,

            prediction=
                "NORMAL",

            failure_probability=
                failure_probability,

            failure_type=
                None,

            shap_values=
                None,

            risk_level=
                risk_level,

            diagnosis_confidence=
                None,
        )

        return {
            "machine_id":
                reading.machine_id,

            "source":
                reading.source,

            "sensor_reading_id":
                sensor_reading_id,

            "prediction_id":
                prediction_id,

            "machine_status":
                "NORMAL",

            "risk_level":
                risk_level,

            "failure_detected":
                False,

            "failure_probability":
                round(
                    failure_probability,
                    6,
                ),

            "failure_threshold":
                round(
                    failure_threshold,
                    2,
                ),

            "predicted_failure_type":
                None,

            "diagnosis_confidence":
                None,

            "class_probabilities":
                None,

            "top_explanations":
                None,
        }


    # ========================================================
    # STAGE 2
    # FAILURE TYPE DIAGNOSIS
    # ========================================================

    predicted_id = int(
        diagnosis_pipeline
        .predict(
            input_df
        )[0]
    )

    probabilities = (
        diagnosis_pipeline
        .predict_proba(
            input_df
        )[0]
    )

    predicted_failure_type = (
        id_to_label[
            predicted_id
        ]
    )

    diagnosis_confidence = float(
        probabilities[
            predicted_id
        ]
    )


    # --------------------------------------------------------
    # CLASS PROBABILITIES
    # --------------------------------------------------------

    class_probabilities = {}

    for class_id, probability in enumerate(
        probabilities
    ):

        class_name = (
            id_to_label[
                class_id
            ]
        )

        class_probabilities[
            class_name
        ] = round(
            float(probability),
            6,
        )


    # ========================================================
    # SHAP EXPLAINABILITY
    # ========================================================

    transformed_input = (
        diagnosis_preprocessor
        .transform(
            input_df
        )
    )

    transformed_input_df = (
        pd.DataFrame(
            transformed_input,
            columns=
                safe_feature_names,
        )
    )

    shap_result = explainer(
        transformed_input_df
    )

    shap_values = (
        shap_result.values
    )


    # Expected modern format:
    #
    # (samples, features, classes)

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


    if (
        shap_values.shape[1]
        == number_of_features
        and
        shap_values.shape[2]
        == number_of_classes
    ):

        shap_3d = shap_values


    # Alternative format:
    #
    # (samples, classes, features)

    elif (
        shap_values.shape[1]
        == number_of_classes
        and
        shap_values.shape[2]
        == number_of_features
    ):

        shap_3d = np.transpose(
            shap_values,
            (0, 2, 1),
        )


    else:

        raise RuntimeError(
            "Could not determine SHAP "
            "dimensions. "
            f"Received: "
            f"{shap_values.shape}"
        )


    # --------------------------------------------------------
    # SHAP VALUES FOR PREDICTED FAILURE TYPE
    # --------------------------------------------------------

    predicted_class_shap = (
        shap_3d[
            0,
            :,
            predicted_id,
        ]
    )


    transformed_explanation_df = (
        pd.DataFrame(
            {
                "TransformedFeature":
                    clean_feature_names,

                "SHAPValue":
                    predicted_class_shap,
            }
        )
    )


    transformed_explanation_df[
        "Feature"
    ] = (
        transformed_explanation_df[
            "TransformedFeature"
        ]
        .map(
            feature_mapping
        )
    )


    # --------------------------------------------------------
    # AGGREGATE TYPE_H / TYPE_L / TYPE_M
    # --------------------------------------------------------

    explanation_df = (
        transformed_explanation_df
        .groupby(
            "Feature",
            as_index=False,
        )["SHAPValue"]
        .sum()
    )


    explanation_df[
        "AbsoluteSHAP"
    ] = (
        explanation_df[
            "SHAPValue"
        ].abs()
    )


    explanation_df = (
        explanation_df
        .sort_values(
            "AbsoluteSHAP",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )


    # --------------------------------------------------------
    # TOP 3 LOCAL EXPLANATIONS
    # --------------------------------------------------------

    top_explanations = []

    for row in (
        explanation_df
        .head(3)
        .itertuples(
            index=False
        )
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

            direction = "neutral"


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
    # SAVE FAILURE PREDICTION
    # --------------------------------------------------------

    prediction_id = save_prediction(
        sensor_reading_id=
            sensor_reading_id,

        prediction=
            "FAILURE",

        failure_probability=
            failure_probability,

        failure_type=
            predicted_failure_type,

        shap_values=
            top_explanations,

        risk_level=
            risk_level,

        diagnosis_confidence=
            diagnosis_confidence,
    )


    # ========================================================
    # FINAL FAILURE RESPONSE
    # ========================================================

    return {
        "machine_id":
            reading.machine_id,

        "source":
            reading.source,

        "sensor_reading_id":
            sensor_reading_id,

        "prediction_id":
            prediction_id,

        "machine_status":
            "FAILURE",

        "risk_level":
            risk_level,

        "failure_detected":
            True,

        "failure_probability":
            round(
                failure_probability,
                6,
            ),

        "failure_threshold":
            round(
                failure_threshold,
                2,
            ),

        "predicted_failure_type":
            predicted_failure_type,

        "diagnosis_confidence":
            round(
                diagnosis_confidence,
                6,
            ),

        "class_probabilities":
            class_probabilities,

        "top_explanations":
            top_explanations,
    }