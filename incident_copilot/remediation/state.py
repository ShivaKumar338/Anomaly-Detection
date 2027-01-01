
from typing import Any, TypedDict

from incident_copilot.rca.schemas import RCAReport
from incident_copilot.remediation.schemas import (
    RemediationPlan,
    RemediationRecommendation,
)


class RemediationState(TypedDict):
    """Shared state passed between remediation workflow nodes."""

    # Validated input from Phase 3 RCA.
    rca_report: RCAReport

    # Incident context retained for recommendation generation.
    incident_id: str
    incident_context: dict[str, Any]

    # Candidate and validated recommendations.
    candidate_recommendations: list[dict[str, Any]]
    recommendations: list[RemediationRecommendation]

    # Node-level processing results.
    validation_errors: list[str]
    limitations: list[str]

    # Workflow status.
    remediation_status: str

    # Final output.
    remediation_plan: RemediationPlan | None

    # Unexpected processing errors.
    errors: list[str]
