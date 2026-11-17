
from unittest.mock import patch, Mock
import main

statuses = [
    "NORMAL",
    "FAILURE",
    "FAILURE",
    "NORMAL",
    "FAILURE",
]

responses = []

for status in statuses:
    response = Mock()
    response.ok = True
    response.status_code = 200
    response.json.return_value = {
        "machine_status": status,
        "failure_detected": status == "FAILURE",
        "failure_probability": 0.95 if status == "FAILURE" else 0.01,
        "risk_level": "HIGH" if status == "FAILURE" else "LOW",
        "predicted_failure_type": "PWF" if status == "FAILURE" else None,
        "prediction_id": 1,
        "top_explanations": [],
    }
    responses.append(response)

with (
    patch.object(main.requests, "post", side_effect=responses),
    patch.object(main, "send_to_thingsboard"),
    patch.object(main, "send_failure_notification", return_value=True) as email_mock,
    patch.object(main.time, "sleep", side_effect=[None] * 4 + [KeyboardInterrupt]),
):
    main.run_simulator()

    print("\nEXPECTED EMAILS: 2")
    print("ACTUAL EMAILS:", email_mock.call_count)

    assert email_mock.call_count == 2
    print("TEST PASSED: No duplicate failure emails!")
