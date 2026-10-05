import json
import os

import psycopg2
from psycopg2 import sql

import json
import os
from pathlib import Path

import psycopg2
from dotenv import load_dotenv


# ============================================================
# ENVIRONMENT
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL was not found in the .env file."
    )


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_connection():
    """
    Create and return a new PostgreSQL connection.
    """
    return psycopg2.connect(DATABASE_URL)


# ============================================================
# SAVE SENSOR READING
# ============================================================

def save_sensor_reading(
    machine_id,
    source,
    product_type,
    air_temperature,
    process_temperature,
    rotational_speed,
    torque,
    tool_wear,
):
    connection = get_connection()

    try:
        with connection.cursor() as cursor:

            cursor.execute(
                """
                INSERT INTO sensor_readings (
                    machine_id,
                    source,
                    product_type,
                    air_temperature,
                    process_temperature,
                    rotational_speed,
                    torque,
                    tool_wear
                )
                VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s, %s
                )
                RETURNING id;
                """,
                (
                    machine_id,
                    source,
                    product_type,
                    air_temperature,
                    process_temperature,
                    int(rotational_speed),
                    torque,
                    int(tool_wear),
                ),
            )

            sensor_reading_id = cursor.fetchone()[0]

        connection.commit()

        return sensor_reading_id

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# ============================================================
# SAVE PREDICTION
# ============================================================

def save_prediction(
    sensor_reading_id,
    prediction,
    failure_probability,
    failure_type=None,
    shap_values=None,
    risk_level=None,
    diagnosis_confidence=None,
):
    connection = get_connection()

    try:
        with connection.cursor() as cursor:

            cursor.execute(
                """
                INSERT INTO predictions (
                    sensor_reading_id,
                    prediction,
                    failure_probability,
                    failure_type,
                    shap_values,
                    risk_level,
                    diagnosis_confidence
                )
                VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s
                )
                RETURNING id;
                """,
                (
                    sensor_reading_id,
                    prediction,
                    failure_probability,
                    failure_type,
                    json.dumps(shap_values)
                    if shap_values is not None
                    else None,
                    risk_level,
                    diagnosis_confidence,
                ),
            )

            prediction_id = cursor.fetchone()[0]

        connection.commit()

        return prediction_id

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()