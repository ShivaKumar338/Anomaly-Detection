
from typing import Any, Literal, TypedDict


InvestigationStatus = Literal[
    "pending",
    "in_progress",
    "completed",
    "failed",
]

EvidenceSourceStatus = Literal[
    "pending",
    "completed",
    "unavailable",
    "failed",
]


class InvestigationState(TypedDict):
    """Shared state passed between LangGraph investigation nodes."""

    incident_id: str

    incident_context: dict[str, Any]

    investigation_plan: list[str]

    collected_evidence: list[dict[str, Any]]

    # Optional input data supplied by external telemetry and log sources.
    telemetry_records: list[dict[str, Any]]
    telemetry_thresholds: dict[str, float]

    log_records: list[dict[str, Any]]
    log_start_time: Any
    log_end_time: Any

    # Track each evidence source independently.
    anomaly_evidence_status: EvidenceSourceStatus
    telemetry_evidence_status: EvidenceSourceStatus
    log_evidence_status: EvidenceSourceStatus

    investigation_status: InvestigationStatus

    errors: list[str]
