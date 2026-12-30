
from typing import Any, Literal, TypedDict

from incident_copilot.rca.schemas import (
    RCAConclusion,
    RCAReport,
    RootCauseHypothesis,
)

RCAStatus = Literal[
    "pending",
    "in_progress",
    "completed",
    "inconclusive",
    "failed",
]


class RCAState(TypedDict):
    """Shared state passed between LangGraph RCA nodes."""

    # Incident and previously collected investigation data.
    incident_id: str
    incident_context: dict[str, Any]
    collected_evidence: list[dict[str, Any]]

    # Original inputs retained for evidence correlation.
    telemetry_records: list[dict[str, Any]]
    telemetry_thresholds: dict[str, float]

    log_records: list[dict[str, Any]]
    log_start_time: Any
    log_end_time: Any

    # Status of the evidence sources from Phase 2.
    anomaly_evidence_status: str
    telemetry_evidence_status: str
    log_evidence_status: str

    # RCA processing status.
    rca_status: RCAStatus

    # Intermediate agent outputs.
    correlation_result: dict[str, Any]

    # Retrieved knowledge is contextual information, not incident evidence.
    knowledge_context: list[dict[str, Any]]

    reasoning_result: Any
    validated_reasoning: Any

    # RCA hypotheses and conclusion.
    hypotheses: list[RootCauseHypothesis]
    selected_hypothesis_id: str | None

    conclusion: RCAConclusion | None
    summary: str | None
    limitations: list[str]

    # Final validated RCA report.
    rca_report: RCAReport | None

    # Errors encountered during RCA processing.
    errors: list[str]
