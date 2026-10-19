
import random
import time
import requests
from datetime import datetime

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


def run_simulator():
    print("=" * 50)
    print("INTELLIGENT MACHINE MONITORING")
    print("Python Sensor Simulator")
    print("Sending readings every 5 seconds")
    print("Press Ctrl+C to stop")
    print("=" * 50)

    reading_number = 0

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
