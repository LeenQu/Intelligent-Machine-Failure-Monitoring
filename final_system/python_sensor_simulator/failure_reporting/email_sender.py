
# import os
# import smtplib
# from email.message import EmailMessage
# from pathlib import Path

# from dotenv import load_dotenv

# # Load credentials from the simulator's .env file
# ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
# load_dotenv(ENV_PATH)


# def send_failure_report(pdf_path, machine_id):
#     sender = os.getenv("SENDER_EMAIL")
#     receiver = os.getenv("RECEIVER_EMAIL")
#     password = os.getenv("GMAIL_APP_PASSWORD")

#     if not all([sender, receiver, password]):
#         raise ValueError("Missing Gmail settings in .env")

#     pdf_path = Path(pdf_path)

#     message = EmailMessage()
#     message["From"] = sender
#     message["To"] = receiver
#     message["Subject"] = (
#         f"Machine Failure Report - {machine_id}"
#     )

#     message.set_content(
#         "Dear Maintenance Engineer,\n\n"
#         f"A failure has been detected in {machine_id}.\n\n"
#         "Please find the attached PDF report containing "
#         "sensor readings and AI explanations.\n\n"
#         "Machine Health Monitoring System"
#     )

#     with pdf_path.open("rb") as pdf_file:
#         message.add_attachment(
#             pdf_file.read(),
#             maintype="application",
#             subtype="pdf",
#             filename=f"Machine_Failure_Report_{machine_id}.pdf",
#         )

#     with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as smtp:
#         smtp.login(sender, password)
#         smtp.send_message(message)

#     print(f"SUCCESS: Failure report sent to {receiver}")
#     return True

# new version of email sender with updated email content and subject line


import os
import smtplib
from email.message import EmailMessage
from pathlib import Path

from dotenv import load_dotenv

# Load credentials from the simulator's .env file
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)


# ============================================================
# EARLY WARNING EMAIL
# Send a preventive alert before a predicted machine failure
# ============================================================

def send_early_warning_email(sensor_data, result):

    sender = os.getenv("SENDER_EMAIL")
    receiver = os.getenv("RECEIVER_EMAIL")
    password = os.getenv("GMAIL_APP_PASSWORD")

    if not all([sender, receiver, password]):
        raise ValueError("Missing Gmail settings in .env")

    machine_id = sensor_data["machine_id"]

    message = EmailMessage()
    message["From"] = sender
    message["To"] = receiver
    message["Subject"] = (
        f"EARLY WARNING - High Risk Detected - {machine_id}"
    )

    message.set_content(
        "Dear Maintenance Engineer,\n\n"
        f"A HIGH RISK condition has been detected in {machine_id}.\n\n"
        "The machine is currently classified as NORMAL by "
        "the failure prediction model, but its sensor readings "
        "indicate a high-risk condition.\n\n"
        "Please inspect the machine and take preventive action "
        "to reduce the possibility of failure.\n\n"
        "SENSOR READINGS\n"
        f"Air Temperature: {sensor_data['air_temperature']} K\n"
        f"Process Temperature: {sensor_data['process_temperature']} K\n"
        f"Rotational Speed: {sensor_data['rotational_speed']} rpm\n"
        f"Torque: {sensor_data['torque']} Nm\n"
        f"Tool Wear: {sensor_data['tool_wear']} min\n\n"
        "Risk Level: HIGH\n"
        f"Machine Status: {result.get('machine_status')}\n\n"
        "This is a preventive warning, not a confirmation "
        "that machine failure has occurred.\n\n"
        "Machine Health Monitoring System"
    )

    with smtplib.SMTP_SSL(
        "smtp.gmail.com", 465, timeout=30
    ) as smtp:
        smtp.login(sender, password)
        smtp.send_message(message)

    print(f"SUCCESS: Early warning sent to {receiver}")
    return True


# ============================================================
# FAILURE REPORT EMAIL
# Send the detailed PDF report after failure prediction
# ============================================================

def send_failure_report(pdf_path, machine_id):

    sender = os.getenv("SENDER_EMAIL")
    receiver = os.getenv("RECEIVER_EMAIL")
    password = os.getenv("GMAIL_APP_PASSWORD")

    if not all([sender, receiver, password]):
        raise ValueError("Missing Gmail settings in .env")

    pdf_path = Path(pdf_path)

    message = EmailMessage()
    message["From"] = sender
    message["To"] = receiver
    message["Subject"] = (
        f"Machine Failure Report - {machine_id}"
    )

    message.set_content(
        "Dear Maintenance Engineer,\n\n"
        f"A failure has been detected in {machine_id}.\n\n"
        "Please find the attached PDF report containing "
        "sensor readings and AI explanations.\n\n"
        "Machine Health Monitoring System"
    )

    with pdf_path.open("rb") as pdf_file:
        message.add_attachment(
            pdf_file.read(),
            maintype="application",
            subtype="pdf",
            filename=f"Machine_Failure_Report_{machine_id}.pdf",
        )

    with smtplib.SMTP_SSL(
        "smtp.gmail.com", 465, timeout=30
    ) as smtp:
        smtp.login(sender, password)
        smtp.send_message(message)

    print(f"SUCCESS: Failure report sent to {receiver}")
    return True
