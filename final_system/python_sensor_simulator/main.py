
# ============================================================
# OLD VERSION - PRESERVED FOR REFERENCE
# ============================================================

# import random
# import time
# import requests
# from datetime import datetime

# API_URL = (
#     "https://intelligent-machine-failure-monitoring."
#     "onrender.com/predict"
# )

# MACHINE_ID = "M-001"
# INTERVAL_SECONDS = 5

# def generate_sensor_reading():
#     """Generate simulated industrial machine sensor readings."""
#
#     if random.random() < 0.20:
#         scenario = random.choice(
#             ["low_speed", "high_torque", "high_wear"]
#         )
#
#         if scenario == "low_speed":
#             rotational_speed = random.randint(1100, 1250)
#             torque = round(random.uniform(25, 45), 2)
#             tool_wear = random.randint(0, 180)
#
#         elif scenario == "high_torque":
#             rotational_speed = random.randint(1350, 1800)
#             torque = round(random.uniform(61, 75), 2)
#             tool_wear = random.randint(0, 180)
#
#         else:
#             rotational_speed = random.randint(1350, 1800)
#             torque = round(random.uniform(25, 45), 2)
#             tool_wear = random.randint(201, 250)
#
#     else:
#         rotational_speed = random.randint(1400, 1800)
#         torque = round(random.uniform(20, 44), 2)
#         tool_wear = random.randint(0, 150)
#
#     return {
#         "machine_id": MACHINE_ID,
#         "source": "local_simulator",
#         "product_type": random.choice(["L", "M", "H"]),
#         "air_temperature": round(random.uniform(295, 304), 2),
#         "process_temperature": round(random.uniform(305, 314), 2),
#         "rotational_speed": rotational_speed,
#         "torque": torque,
#         "tool_wear": tool_wear,
#     }
#
#
# def run_simulator():
#     print("=" * 50)
#     print("INTELLIGENT MACHINE MONITORING")
#     print("Python Sensor Simulator")
#     print("Sending readings every 5 seconds")
#     print("Press Ctrl+C to stop")
#     print("=" * 50)
#
#     reading_number = 0
#
#     try:
#         while True:
#             reading_number += 1
#             sensor_data = generate_sensor_reading()
#
#             print(f"\n[{datetime.now():%H:%M:%S}]")
#             print(f"Reading #{reading_number}")
#             print("Sensor data:", sensor_data)
#
#             try:
#                 response = requests.post(
#                     API_URL,
#                     json=sensor_data,
#                     timeout=90
#                 )
#
#                 print("HTTP Status:", response.status_code)
#
#                 if response.ok:
#                     result = response.json()
#
#                     probability = result.get(
#                         "failure_probability"
#                     )
#
#                     if probability is not None:
#                         probability = f"{probability * 100:.2f}%"
#
#                     print("Machine Status:",
#                           result.get("machine_status"))
#                     print("Risk Level:",
#                           result.get("risk_level"))
#                     print("Failure Detected:",
#                           result.get("failure_detected"))
#                     print("Failure Probability:",
#                           probability)
#                     print("Failure Type:",
#                           result.get("predicted_failure_type"))
#
#                     print("Prediction ID:",
#                           result.get("prediction_id"))
#
#                 else:
#                     print("API Error:", response.text)
#
#             except requests.exceptions.RequestException as error:
#                 print("Connection Error:", error)
#
#             print("-" * 50)
#             time.sleep(INTERVAL_SECONDS)
#
#     except KeyboardInterrupt:
#         print("\nSimulator stopped.")
#
#
# if __name__ == "__main__":
#     run_simulator()


# ============================================================
# IMPORTS
# ============================================================

import random
import time
import requests
import paho.mqtt.client as mqtt
import os
import json
import tempfile

from dotenv import load_dotenv
from pathlib import Path
from datetime import datetime

from failure_reporting.report_generator import generate_report

from failure_reporting.email_sender import (
    send_failure_report,
    send_early_warning_email,
)


# ============================================================
# ENVIRONMENT CONFIGURATION
# ============================================================

load_dotenv(Path(__file__).with_name(".env"))

THINGSBOARD_HOST = os.getenv("THINGSBOARD_HOST")
THINGSBOARD_PORT = int(os.getenv("THINGSBOARD_PORT", "1883"))
THINGSBOARD_TOKEN = os.getenv("THINGSBOARD_TOKEN")


# ============================================================
# SYSTEM CONFIGURATION
# ============================================================

# Original hosted API URL - preserved
# API_URL = (
#     "https://intelligent-machine-failure-monitoring."
#     "onrender.com/predict"
# )

# Temporary local API URL for testing
API_URL = "http://127.0.0.1:8000/predict"

MACHINE_ID = "M-001"

# Time between consecutive sensor readings
INTERVAL_SECONDS = 5

# Maximum number of API connection attempts
MAX_RETRIES = 3

# Waiting time between failed attempts
RETRY_DELAY = 2


# ============================================================
# SENSOR DATA GENERATION
# ============================================================

# OLD VERSION - PRESERVED
#
# def generate_sensor_reading():
#     """Generate simulated industrial machine sensor readings."""
#
#     risk_scenario = random.random()
#
#     # 70%: Normal operating conditions
#     if risk_scenario < 0.70:
#
#         rotational_speed = random.randint(1400, 1800)
#         torque = round(random.uniform(20, 44), 2)
#         tool_wear = random.randint(0, 150)
#
#     # 15%: Medium-risk operating conditions
#     elif risk_scenario < 0.85:
#
#         rotational_speed = random.randint(1400, 1800)
#         torque = round(random.uniform(45, 60), 2)
#         tool_wear = random.randint(0, 200)
#
#     # 15%: High-risk operating conditions
#     else:
#
#         scenario = random.choice(
#             ["low_speed", "high_torque", "high_wear"]
#         )
#
#         if scenario == "low_speed":
#             rotational_speed = random.randint(1100, 1250)
#             torque = round(random.uniform(25, 45), 2)
#             tool_wear = random.randint(0, 180)
#
#         elif scenario == "high_torque":
#             rotational_speed = random.randint(1350, 1800)
#             torque = round(random.uniform(61, 75), 2)
#             tool_wear = random.randint(0, 180)
#
#         else:
#             rotational_speed = random.randint(1350, 1800)
#             torque = round(random.uniform(25, 45), 2)
#             tool_wear = random.randint(201, 250)
#
#     return {
#         "machine_id": MACHINE_ID,
#         "source": "local_simulator",
#         "product_type": random.choice(["L", "M", "H"]),
#         "air_temperature": round(random.uniform(295, 304), 2),
#         "process_temperature": round(random.uniform(305, 314), 2),
#         "rotational_speed": rotational_speed,
#         "torque": torque,
#         "tool_wear": tool_wear,
#     }


# NEW VERSION - UPDATED RISK RULES

def generate_sensor_reading():
    """Generate sensor readings based on the updated risk rules."""

    risk_scenario = random.random()

    # Default temperature readings
    air_temperature = round(random.uniform(299, 301), 2)

    process_temperature = round(
        random.uniform(air_temperature + 9, air_temperature + 11), 2
    )

    # 70%: LOW risk
    if risk_scenario < 0.70:

        rotational_speed = random.randint(1400, 1800)
        torque = round(random.uniform(20, 39), 2)
        tool_wear = random.randint(0, 200)

    # 15%: MEDIUM risk
    elif risk_scenario < 0.85:

        rotational_speed = random.randint(1400, 1800)
        torque = round(random.uniform(40, 60), 2)
        tool_wear = random.randint(0, 200)

    # 15%: HIGH risk
    else:

        scenario = random.choice(
            ["low_speed", "high_torque", "high_wear"]
        )

        if scenario == "low_speed":

            rotational_speed = random.randint(1100, 1300)
            torque = round(random.uniform(25, 39), 2)
            tool_wear = random.randint(0, 180)

            # Ensure the HDF-related temperature condition
            process_temperature = round(
                air_temperature + random.uniform(6, 8), 2
            )

        elif scenario == "high_torque":

            rotational_speed = random.randint(1350, 1800)
            torque = round(random.uniform(61, 75), 2)
            tool_wear = random.randint(0, 180)

        else:

            rotational_speed = random.randint(1400, 1800)
            torque = round(random.uniform(25, 39), 2)
            tool_wear = random.randint(241, 253)

    return {
        "machine_id": MACHINE_ID,
        "source": "local_simulator",
        "product_type": random.choice(["L", "M", "H"]),
        "air_temperature": air_temperature,
        "process_temperature": process_temperature,
        "rotational_speed": rotational_speed,
        "torque": torque,
        "tool_wear": tool_wear,
    }

# temporary test: generate continuous HIGH risk readings
# def generate_sensor_reading():
#     """Temporary test: generate continuous HIGH risk readings."""

#     air_temperature = round(random.uniform(299, 301), 2)

#     # HIGH risk through high torque
#     process_temperature = round(
#         air_temperature + random.uniform(9, 11), 2
#     )

#     return {
#         "machine_id": MACHINE_ID,
#         "source": "local_simulator",
#         "product_type": random.choice(["L", "M", "H"]),
#         "air_temperature": air_temperature,
#         "process_temperature": process_temperature,
#         "rotational_speed": random.randint(1400, 1800),
#         "torque": round(random.uniform(65, 70), 2),
#         "tool_wear": random.randint(50, 150),
#     }



# ============================================================
# API REQUEST WITH RETRY
# ============================================================

def send_to_api(sensor_data):

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = requests.post(
                API_URL,
                json=sensor_data,
                timeout=90
            )

            # Return the response if the API request succeeds
            if response.ok:
                return response

            # Do not retry client errors (400-499)
            if 400 <= response.status_code < 500:
                print("API Error:", response.status_code)
                print("Details:", response.text)
                return None

            # Retry server errors (500 and above)
            print(
                f"API returned status {response.status_code}. "
                f"Attempt {attempt}/{MAX_RETRIES}"
            )

        except requests.exceptions.RequestException as error:

            print(f"Connection Error: {error}")
            print(
                f"API attempt {attempt}/{MAX_RETRIES} failed."
            )

        # Wait before the next attempt, if attempts remain
        if attempt < MAX_RETRIES:
            print(f"Retrying in {RETRY_DELAY} seconds...")
            time.sleep(RETRY_DELAY)

    print("API request failed after all retry attempts.")
    return None


# ============================================================
# THINGSBOARD MQTT
# ============================================================

def send_to_thingsboard(sensor_data, result):

    machine_status = result.get("machine_status")
    risk_level = result.get("risk_level")

    # Select LED color according to machine status
    if machine_status == "FAILURE":
        led_color = "#ef4444"  # Red

    elif machine_status == "NORMAL" and risk_level in ("HIGH", "MEDIUM"):
        led_color = "#f59e0b"  # Yellow

    elif machine_status == "NORMAL" and risk_level == "LOW":
        led_color = "#22c55e"  # Green

    else:
        led_color = "#9ca3af"  # Gray - Unknown

    # Combine sensor readings with prediction results
    telemetry = {
        **sensor_data,
        "machine_status": machine_status,
        "risk_level": risk_level,
        "led_color": led_color,
        "failure_detected": result.get("failure_detected"),
        "failure_probability": result.get("failure_probability"),
        "predicted_failure_type": (
            result.get("predicted_failure_type") or "None"
        ),
        "prediction_id": result.get("prediction_id"),
        "top_explanations": json.dumps(
            result.get("top_explanations") or []
        ),
    }

    # Check whether the device token is available
    if not THINGSBOARD_TOKEN:
        print("ThingsBoard Error: Missing device token")
        return

    # Create MQTT client and authenticate
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2
    )

    client.username_pw_set(THINGSBOARD_TOKEN)

    try:
        # Connect to ThingsBoard
        client.connect(
            THINGSBOARD_HOST,
            THINGSBOARD_PORT,
            60
        )

        client.loop_start()

        # Publish telemetry data
        info = client.publish(
            "v1/devices/me/telemetry",
            json.dumps(telemetry),
            qos=1
        )

        info.wait_for_publish(timeout=10)

        print("ThingsBoard Publish Status:", info.rc)

    except Exception as error:
        print("ThingsBoard Error:", error)

    finally:
        client.disconnect()
        client.loop_stop()


# ============================================================
# FAILURE NOTIFICATION
# ============================================================

# OLD FAILURE NOTIFICATION - PRESERVED
#
# def send_failure_notification(sensor_data, result):
#
#     try:
#         with tempfile.TemporaryDirectory() as temp_dir:
#
#             pdf_path = generate_report(
#                 sensor_data,
#                 result,
#                 temp_dir
#             )
#
#             send_failure_report(
#                 pdf_path,
#                 sensor_data["machine_id"]
#             )
#
#         print("SUCCESS: Failure report emailed.")
#         return True
#
#     except Exception as error:
#         print("Failure Report Error:", error)
#         return False


# NEW EARLY WARNING NOTIFICATION

def send_early_warning_notification(sensor_data, result):

    try:
        send_early_warning_email(
            sensor_data,
            result
        )

        print("SUCCESS: Early warning emailed.")
        return True

    except Exception as error:
        print("Early Warning Error:", error)
        return False


# NEW FAILURE NOTIFICATION
# PDF report with sensor readings and AI explanations

def send_failure_notification(sensor_data, result):

    try:
        # Create a temporary directory for the PDF report
        with tempfile.TemporaryDirectory() as temp_dir:

            # Generate the failure report
            pdf_path = generate_report(
                sensor_data,
                result,
                temp_dir
            )

            # Send the generated PDF report by email
            send_failure_report(
                pdf_path,
                sensor_data["machine_id"]
            )

        print("SUCCESS: Failure report emailed.")
        return True

    except Exception as error:
        print("Failure Report Error:", error)
        return False


# ============================================================
# MAIN SIMULATOR
# ============================================================

def run_simulator():

    # Display simulator information
    print("=" * 50)
    print("INTELLIGENT MACHINE MONITORING")
    print("Python Sensor Simulator")
    print("Sending readings every 5 seconds")
    print("Press Ctrl+C to stop")
    print("=" * 50)

    reading_number = 0

    # Prevent repeated emails while the same condition continues
    failure_report_sent = False
    high_risk_alert_sent = False

    try:
        while True:

            # Generate a new sensor reading
            reading_number += 1
            sensor_data = generate_sensor_reading()

            # Display reading information
            print(
                f"\n[{datetime.now():%H:%M:%S}]"
                f"  |  Reading #{reading_number}"
            )

            # Display machine information
            print("\nMACHINE INFORMATION")
            print(f"Machine ID          : {sensor_data['machine_id']}")
            print(f"Type                : {sensor_data['product_type']}")

            # Display sensor readings
            print("\nSENSOR READINGS")
            print(f"Air Temperature     : {sensor_data['air_temperature']} K")
            print(f"Process Temperature : {sensor_data['process_temperature']} K")
            print(f"Rotational Speed    : {sensor_data['rotational_speed']} rpm")
            print(f"Torque              : {sensor_data['torque']} Nm")
            print(f"Tool Wear           : {sensor_data['tool_wear']} min")

            print("-" * 40)

            # Send readings to FastAPI
            response = send_to_api(sensor_data)

            # Continue only if a valid API response is received
            if response is not None:

                result = response.json()

                # Convert failure probability to percentage
                probability = result.get("failure_probability")

                if probability is not None:
                    probability = f"{probability * 100:.2f}%"
                else:
                    probability = "N/A"

                # Display prediction results
                print("\nPREDICTION RESULTS")
                print(f"HTTP Status         : {response.status_code}")
                print(f"Machine Status      : {result.get('machine_status')}")
                print(f"Risk Level          : {result.get('risk_level')}")
                print(f"Failure Detected    : {result.get('failure_detected')}")
                print(f"Failure Probability : {probability}")
                print(f"Failure Type        : {result.get('predicted_failure_type')}")
                print(f"Prediction ID       : {result.get('prediction_id')}")

                # Send sensor data and predictions to ThingsBoard
                send_to_thingsboard(sensor_data, result)

                # Read prediction outputs
                machine_status = result.get("machine_status")
                risk_level = result.get("risk_level")

                # =================================================
                # EARLY WARNING
                # HIGH risk while the model predicts NORMAL
                # =================================================

                if risk_level == "HIGH" and machine_status == "NORMAL":

                    if not high_risk_alert_sent:

                        print(
                            "\nHIGH RISK detected. "
                            "Sending early warning..."
                        )

                        success = send_early_warning_notification(
                            sensor_data,
                            result
                        )

                        # Mark as sent only if email succeeds
                        if success:
                            high_risk_alert_sent = True

                    else:
                        print(
                            "HIGH risk continues. "
                            "Early warning already sent."
                        )

                # Reset early warning when risk is no longer HIGH
                elif risk_level != "HIGH":

                    if high_risk_alert_sent:
                        print(
                            "Risk returned to LOW/MEDIUM. "
                            "Early warning reset."
                        )

                    high_risk_alert_sent = False

                # =================================================
                # CRITICAL FAILURE REPORT
                # Send PDF when the model predicts FAILURE
                # =================================================

                if machine_status == "FAILURE":

                    if not failure_report_sent:

                        print(
                            "\nFailure predicted. "
                            "Generating detailed report..."
                        )

                        success = send_failure_notification(
                            sensor_data,
                            result
                        )

                        # Mark as sent only if email succeeds
                        if success:
                            failure_report_sent = True

                    else:
                        print(
                            "Failure prediction continues. "
                            "Report already sent."
                        )

                # Reset failure alert when status returns to NORMAL
                elif machine_status == "NORMAL":

                    if failure_report_sent:
                        print(
                            "Machine status returned to NORMAL. "
                            "Failure alert reset."
                        )

                    failure_report_sent = False

            # Handle a failed API request without stopping the simulator
            else:
                print(
                    "No prediction received for this reading. "
                    "Moving to the next reading."
                )

            # Finish the current reading
            print("\n" + "=" * 50)

            # Wait before the next reading
            time.sleep(INTERVAL_SECONDS)

    except KeyboardInterrupt:
        print("\nSimulator stopped.")


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_simulator()
