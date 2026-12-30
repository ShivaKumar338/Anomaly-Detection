
from collections.abc import Callable
from typing import Any

from incident_copilot.investigation.context_loader import (
    load_incident_context,
)
from incident_copilot.investigation.log_inspector import inspect_logs
from incident_copilot.investigation.planner import (
    investigation_planner_node,
)
from incident_copilot.investigation.state import InvestigationState
from incident_copilot.investigation.telemetry import inspect_telemetry
from incident_copilot.investigation.tools import (
    inspect_anomaly_evidence,
)
from incident_copilot.storage.incident_repository import IncidentRepository


def create_context_agent(
    repository: IncidentRepository,
) -> Callable[[InvestigationState], dict[str, Any]]:
    """Create an agent that loads the incident context."""

    def context_agent(
        state: InvestigationState,
    ) -> dict[str, Any]:
        try:
            context = load_incident_context(
                state["incident_id"],
                repository,
            )

            return {
                "incident_context": context,
                "investigation_status": "in_progress",
            }

        # Agent boundary: convert unexpected failures into workflow state.
        except Exception as exc:  # noqa: BLE001
            return {
                "investigation_status": "failed",
                "errors": [
                    *state.get("errors", []),
                    f"Incident context loading failed: {exc}",
                ],
            }

    return context_agent


def planning_agent(
    state: InvestigationState,
) -> dict[str, Any]:
    """Generate investigation tasks using the existing planner."""

    result = investigation_planner_node(state)

    if result.get("investigation_status") == "failed":
        return {
            **result,
            "errors": [
                *state.get("errors", []),
                *result.get("errors", []),
            ],
        }

    return result


def anomaly_evidence_agent(
    state: InvestigationState,
) -> dict[str, Any]:
    """Collect recorded anomaly detection evidence."""

    try:
        evidence = inspect_anomaly_evidence(
            state["incident_context"]
        )

        return {
            "collected_evidence": [
                *state.get("collected_evidence", []),
                evidence,
            ],
            "anomaly_evidence_status": "completed",
        }

        # Agent boundary: preserve evidence inspection failures.
    except Exception as exc:  # noqa: BLE001
        return {
            "anomaly_evidence_status": "failed",
            "errors": [
                *state.get("errors", []),
                f"Anomaly evidence inspection failed: {exc}",
            ],
        }


def telemetry_evidence_agent(
    state: InvestigationState,
) -> dict[str, Any]:
    """Inspect telemetry when records are available."""

    records = state.get("telemetry_records", [])

    if not records:
        return {
            "telemetry_evidence_status": "unavailable",
        }

    try:
        evidence = inspect_telemetry(
            records,
            thresholds=state.get("telemetry_thresholds", {}),
        )

        return {
            "collected_evidence": [
                *state.get("collected_evidence", []),
                evidence,
            ],
            "telemetry_evidence_status": "completed",
        }

        # Agent boundary: preserve telemetry inspection failures.
    except Exception as exc:  # noqa: BLE001
        return {
            "telemetry_evidence_status": "failed",
            "errors": [
                *state.get("errors", []),
                f"Telemetry inspection failed: {exc}",
            ],
        }


def log_evidence_agent(
    state: InvestigationState,
) -> dict[str, Any]:
    """Inspect system logs when records are available."""

    records = state.get("log_records", [])

    if not records:
        return {
            "log_evidence_status": "unavailable",
        }

    try:
        evidence = inspect_logs(
            records,
            start_time=state.get("log_start_time"),
            end_time=state.get("log_end_time"),
        )

        return {
            "collected_evidence": [
                *state.get("collected_evidence", []),
                evidence,
            ],
            "log_evidence_status": "completed",
        }

        # Agent boundary: preserve log inspection failures.
    except Exception as exc:  # noqa: BLE001
        return {
            "log_evidence_status": "failed",
            "errors": [
                *state.get("errors", []),
                f"Log inspection failed: {exc}",
            ],
        }


def investigation_finalizer_agent(
    state: InvestigationState,
) -> dict[str, Any]:
    """Determine the final status of evidence collection."""

    source_statuses = [
        state.get("anomaly_evidence_status", "pending"),
        state.get("telemetry_evidence_status", "pending"),
        state.get("log_evidence_status", "pending"),
    ]

    if (
        state.get("investigation_status") == "failed"
        or "failed" in source_statuses
    ) or "pending" in source_statuses:
        status = "failed"
    else:
        status = "completed"

    return {
        "investigation_status": status,
    }
