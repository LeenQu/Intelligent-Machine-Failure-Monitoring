
import os
import smtplib
from email.message import EmailMessage
from pathlib import Path

from dotenv import load_dotenv

# Load credentials from the simulator's .env file
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)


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

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as smtp:
        smtp.login(sender, password)
        smtp.send_message(message)

    print(f"SUCCESS: Failure report sent to {receiver}")
    return True
