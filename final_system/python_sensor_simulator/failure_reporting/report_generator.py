
import json
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path


TEMPLATE_PATH = Path(__file__).with_name("report_template.tex")


def latex_escape(value):
    """Make dynamic text safe for LaTeX."""
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }

    return "".join(replacements.get(c, c) for c in text)


def build_shap_table(explanations):
    """Build the SHAP explanation table."""
    if isinstance(explanations, str):
        try:
            explanations = json.loads(explanations)
        except json.JSONDecodeError:
            explanations = []

    if not isinstance(explanations, list) or not explanations:
        return "No SHAP explanations available."

    rows = [
        r"\begin{tabular}{lr}",
        r"\hline",
        r"Feature & SHAP Value\\",
        r"\hline",
    ]

    for item in explanations:
        if not isinstance(item, dict):
            continue

        feature = (
            item.get("feature")
            or item.get("feature_name")
            or "Unknown"
        )

        value = item.get("shap_value")
        if value is None:
            value = item.get("value", "N/A")

        rows.append(
            f"{latex_escape(feature)} & "
            f"{latex_escape(value)}" + r"\\"
        )

    rows.extend([
        r"\hline",
        r"\end{tabular}",
    ])

    return "\n".join(rows)


def generate_report(sensor_data, result, output_dir):
    """Generate a PDF report using actual prediction data."""

    template = TEMPLATE_PATH.read_text(encoding="utf-8")

    probability = result.get("failure_probability")
    if probability is None:
        probability_text = "N/A"
    else:
        probability_text = f"{float(probability) * 100:.2f}%"

    failure_type = (
        result.get("predicted_failure_type") or "Unknown"
    )

    recommendations = {
        "PWF": "Inspect power and mechanical load conditions.",
        "HDF": "Inspect cooling and heat dissipation systems.",
        "OSF": "Inspect rotational speed and torque conditions.",
        "TWF": "Inspect tool wear and replace worn tools if needed.",
    }

    recommendation = recommendations.get(
        failure_type,
        "Inspect the machine and perform maintenance checks."
    )

    values = {
        "MACHINE_ID": sensor_data.get("machine_id", "N/A"),
        "REPORT_TIME": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "PRODUCT_TYPE": sensor_data.get("product_type", "N/A"),
        "MACHINE_STATUS": result.get("machine_status", "N/A"),
        "FAILURE_TYPE": failure_type,
        "FAILURE_PROBABILITY": probability_text,
        "AIR_TEMPERATURE": sensor_data.get(
            "air_temperature", "N/A"
        ),
        "PROCESS_TEMPERATURE": sensor_data.get(
            "process_temperature", "N/A"
        ),
        "ROTATIONAL_SPEED": sensor_data.get(
            "rotational_speed", "N/A"
        ),
        "TORQUE": sensor_data.get("torque", "N/A"),
        "TOOL_WEAR": sensor_data.get("tool_wear", "N/A"),
        "RECOMMENDATION": recommendation,
    }

    for key, value in values.items():
        template = template.replace(
            "{{" + key + "}}",
            latex_escape(value)
        )

    shap_table = build_shap_table(
        result.get("top_explanations") or []
    )
    template = template.replace("{{SHAP_TABLE}}", shap_table)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tex_path = output_dir / "machine_report.tex"

    tex_path.write_text(template, encoding="utf-8")

    command = [
        "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-output-directory",
        str(output_dir),
        str(tex_path),
    ]

    subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=output_dir,
    )

    pdf_path = output_dir / "machine_report.pdf"

    if not pdf_path.exists():
        raise FileNotFoundError("PDF generation failed.")

    return pdf_path
