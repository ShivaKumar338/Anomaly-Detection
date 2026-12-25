
from typing import Any


def inspect_anomaly_evidence(
    incident_context: dict[str, Any],
) -> dict[str, Any]:
    """
    Extract and summarize anomaly detection evidence from an incident.

    This tool reports recorded model evidence only.
    It does not infer affected features or root causes.
    """

    if not incident_context:
        raise ValueError("incident_context cannot be empty")

    incident_id = incident_context.get("incident_id")
    machine_id = incident_context.get("machine_id")
    evidence_items = incident_context.get("evidence", [])

    if not isinstance(evidence_items, list) or not evidence_items:
        raise ValueError("Incident contains no anomaly evidence")

    inspected_evidence = []

    for item in evidence_items:
        if not isinstance(item, dict):
            raise ValueError("Each evidence item must be a dictionary")

        mse = item.get("mse")
        threshold = item.get("threshold")

        if mse is None or threshold is None:
            raise ValueError("Evidence must contain mse and threshold")

        inspected_evidence.append(
            {
                "mse": mse,
                "threshold": threshold,
                "model_name": item.get("model_name"),
                "sequence_length": item.get("sequence_length"),
                "start_row": item.get("start_row"),
                "end_row": item.get("end_row"),
                "detected_at": item.get("detected_at"),
                "exceeded_threshold": mse > threshold,
            }
        )

    return {
        "source": "anomaly_detection_model",
        "collection_status": "completed",
        "incident_id": incident_id,
        "machine_id": machine_id,
        "evidence_count": len(inspected_evidence),
        "evidence": inspected_evidence,
        "summary": {
            "total_anomaly_windows": len(inspected_evidence),
            "windows_exceeding_threshold": sum(
                item["exceeded_threshold"]
                for item in inspected_evidence
            ),
        },
    }
