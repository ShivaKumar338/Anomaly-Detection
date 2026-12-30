
from typing import Any

from incident_copilot.investigation.state import InvestigationState


def create_investigation_plan(
    incident_context: dict[str, Any],
) -> list[str]:
    """
    Create an investigation plan based on the incident context.

    This planner identifies evidence collection tasks only.
    It does not perform root cause analysis or remediation.
    """

    if not incident_context:
        raise ValueError("incident_context cannot be empty")

    title = str(incident_context.get("title", "")).lower()
    description = str(incident_context.get("description") or "").lower()
    severity = str(incident_context.get("severity", "")).lower()

    evidence = incident_context.get("evidence", [])

    plan = [
        "Inspect system telemetry around the incident time window.",
        "Examine relevant system logs for unusual events.",
    ]

    if any(term in title + " " + description for term in ["cpu", "processor"]):
        plan.append(
            "Inspect CPU utilization and system load around the anomaly window."
        )

    if any(term in title + " " + description for term in ["memory", "ram"]):
        plan.append(
            "Inspect memory utilization and memory pressure around the anomaly window."
        )

    if any(term in title + " " + description for term in ["disk", "storage", "io"]):
        plan.append(
            "Inspect disk utilization and read/write activity around the anomaly window."
        )

    if severity in {"high", "critical"}:
        plan.append(
            "Prioritize time-correlated telemetry and log evidence because of incident severity."
        )

    if evidence:
        plan.append(
            "Correlate collected evidence with the anomaly detection windows and recorded thresholds."
        )

    return plan


def investigation_planner_node(
    state: InvestigationState,
) -> dict[str, Any]:
    """
    LangGraph node that generates an investigation plan.
    """

    try:
        plan = create_investigation_plan(
            state["incident_context"]
        )

        return {
            "investigation_plan": plan,
            "investigation_status": "in_progress",
        }

    # Intentional workflow boundary: convert unexpected planner failures
    # into structured investigation state.
    except Exception as exc:  # noqa: BLE001
        return {
            "investigation_plan": [],
            "investigation_status": "failed",
            "errors": [f"Investigation planning failed: {exc}"],
        }
