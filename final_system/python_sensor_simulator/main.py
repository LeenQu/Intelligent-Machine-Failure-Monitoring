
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

#     # Most readings represent normal operating conditions.
#     # Occasionally generate a higher-risk scenario.
#     if random.random() < 0.20:
#         scenario = random.choice(["low_speed", "high_torque", "high_wear"])

#         if scenario == "low_speed":
#             rotational_speed = random.randint(1100, 1250)
#             torque = round(random.uniform(25, 45), 2)
#             tool_wear = random.randint(0, 180)

#         elif scenario == "high_torque":
#             rotational_speed = random.randint(1350, 1800)
#             torque = round(random.uniform(61, 75), 2)
#             tool_wear = random.randint(0, 180)

#         else:
#             rotational_speed = random.randint(1350, 1800)
#             torque = round(random.uniform(25, 45), 2)
#             tool_wear = random.randint(201, 250)

#     else:
#         rotational_speed = random.randint(1400, 1800)
#         torque = round(random.uniform(20, 44), 2)
#         tool_wear = random.randint(0, 150)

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


# def run_simulator():
#     print("=" * 50)
#     print("INTELLIGENT MACHINE MONITORING")
#     print("Python Sensor Simulator")
#     print("Sending readings every 5 seconds")
#     print("Press Ctrl+C to stop")
#     print("=" * 50)

#     reading_number = 0

#     try:
#         while True:
#             reading_number += 1
#             sensor_data = generate_sensor_reading()

#             print(f"\n[{datetime.now():%H:%M:%S}]")
#             print(f"Reading #{reading_number}")
#             print("Sensor data:", sensor_data)

#             try:
#                 response = requests.post(
#                     API_URL,
#                     json=sensor_data,
#                     timeout=90
#                 )

#                 print("HTTP Status:", response.status_code)

#                 if response.ok:
#                     result = response.json()

#                     probability = result.get(
#                         "failure_probability"
#                     )

#                     if probability is not None:
#                         probability = f"{probability * 100:.2f}%"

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

#                     print("Prediction ID:",
#                           result.get("prediction_id"))

#                 else:
#                     print("API Error:", response.text)

#             except requests.exceptions.RequestException as error:
#                 print("Connection Error:", error)

#             print("-" * 50)
#             time.sleep(INTERVAL_SECONDS)

#     except KeyboardInterrupt:
#         print("\nSimulator stopped.")


# if __name__ == "__main__":
#     run_simulator()

# Lama's new code

import random
import time
import requests
import paho.mqtt.client as mqtt
import os
import json
from dotenv import load_dotenv
from pathlib import Path
from datetime import datetime

import tempfile
from failure_reporting.report_generator import generate_report
from failure_reporting.email_sender import send_failure_report

load_dotenv(Path(__file__).with_name(".env"))

THINGSBOARD_HOST = os.getenv("THINGSBOARD_HOST")
THINGSBOARD_PORT = int(os.getenv("THINGSBOARD_PORT", "1883"))
THINGSBOARD_TOKEN = os.getenv("THINGSBOARD_TOKEN")

API_URL = (
    "https://intelligent-machine-failure-monitoring."
    "onrender.com/predict"
)

MACHINE_ID = "M-001"
INTERVAL_SECONDS = 5

def generate_sensor_reading():
    """Generate simulated industrial machine sensor readings."""

    # Most readings represent normal operating conditions.
    # Occasionally generate a higher-risk scenario.
    if random.random() < 0.20:
        scenario = random.choice(["low_speed", "high_torque", "high_wear"])

        if scenario == "low_speed":
            rotational_speed = random.randint(1100, 1250)
            torque = round(random.uniform(25, 45), 2)
            tool_wear = random.randint(0, 180)

        elif scenario == "high_torque":
            rotational_speed = random.randint(1350, 1800)
            torque = round(random.uniform(61, 75), 2)
            tool_wear = random.randint(0, 180)

        else:
            rotational_speed = random.randint(1350, 1800)
            torque = round(random.uniform(25, 45), 2)
            tool_wear = random.randint(201, 250)

    else:
        rotational_speed = random.randint(1400, 1800)
        torque = round(random.uniform(20, 44), 2)
        tool_wear = random.randint(0, 150)

    return {
        "machine_id": MACHINE_ID,
        "source": "local_simulator",
        "product_type": random.choice(["L", "M", "H"]),
        "air_temperature": round(random.uniform(295, 304), 2),
        "process_temperature": round(random.uniform(305, 314), 2),
        "rotational_speed": rotational_speed,
        "torque": torque,
        "tool_wear": tool_wear,
    }


def send_to_thingsboard(sensor_data, result):
    machine_status = result.get("machine_status")
    risk_level = result.get("risk_level")

    if machine_status == "FAILURE":
        led_color = "#ef4444"  # Red
    elif machine_status == "NORMAL" and risk_level in ("HIGH", "MEDIUM"):
        led_color = "#f59e0b"  # Yellow
    elif machine_status == "NORMAL" and risk_level == "LOW":
        led_color = "#22c55e"  # Green
    else:
        led_color = "#9ca3af"  # Gray - Unknown

    telemetry = {
        **sensor_data,
        "machine_status": machine_status,
        "risk_level": risk_level,
        "led_color": led_color,
        "failure_detected": result.get("failure_detected"),
        "failure_probability": result.get("failure_probability"),
        "predicted_failure_type": result.get("predicted_failure_type") or "None",
        "prediction_id": result.get("prediction_id"),
        "top_explanations": json.dumps(result.get("top_explanations") or []),
    }

    if not THINGSBOARD_TOKEN:
        print("ThingsBoard Error: Missing device token")
        return

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2
    )
    client.username_pw_set(THINGSBOARD_TOKEN)

    try:
        client.connect(THINGSBOARD_HOST, THINGSBOARD_PORT, 60)
        client.loop_start()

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



def send_failure_notification(sensor_data, result):
    """Generate and email a temporary PDF failure report."""

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = generate_report(
                sensor_data,
                result,
                temp_dir
            )

            send_failure_report(
                pdf_path,
                sensor_data["machine_id"]
            )

        print("SUCCESS: Failure report emailed.")
        return True

    except Exception as error:
        print("Failure Report Error:", error)
        return False


def run_simulator():
    print("=" * 50)
    print("INTELLIGENT MACHINE MONITORING")
    print("Python Sensor Simulator")
    print("Sending readings every 5 seconds")
    print("Press Ctrl+C to stop")
    print("=" * 50)

    
    reading_number = 0
    failure_report_sent = False


    try:
        while True:
            reading_number += 1
            sensor_data = generate_sensor_reading()

            print(f"\n[{datetime.now():%H:%M:%S}]")
            print(f"Reading #{reading_number}")
            print("Sensor data:", sensor_data)

            try:
                response = requests.post(
                    API_URL,
                    json=sensor_data,
                    timeout=90
                )

                print("HTTP Status:", response.status_code)

                if response.ok:
                    result = response.json()

                    probability = result.get(
                        "failure_probability"
                    )

                    if probability is not None:
                        probability = f"{probability * 100:.2f}%"

                    print("Machine Status:",
                          result.get("machine_status"))
                    print("Risk Level:",
                          result.get("risk_level"))
                    print("Failure Detected:",
                          result.get("failure_detected"))
                    print("Failure Probability:",
                          probability)
                    print("Failure Type:",
                          result.get("predicted_failure_type"))

                    print("Prediction ID:",
                          result.get("prediction_id"))

                
                    send_to_thingsboard(sensor_data, result)
                    
                    # Check the actual machine status from XGBoost
                    machine_status = result.get("machine_status")

                    if machine_status == "FAILURE":

                        if not failure_report_sent:
                            print("New failure detected. Generating report...")

                            success = send_failure_notification(
                                sensor_data,
                                result
                            )

                            if success:
                                failure_report_sent = True
                        else:
                            print("Failure continues. Report already sent.")

                    elif machine_status == "NORMAL":

                        if failure_report_sent:
                            print("Machine recovered. Email alert reset.")

                        failure_report_sent = False


                else:
                    print("API Error:", response.text)

            except requests.exceptions.RequestException as error:
                print("Connection Error:", error)

            print("-" * 50)
            time.sleep(INTERVAL_SECONDS)

    except KeyboardInterrupt:
        print("\nSimulator stopped.")


if __name__ == "__main__":
    run_simulator()
