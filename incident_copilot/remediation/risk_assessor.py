
from typing import Any

from incident_copilot.rca.schemas import RCAConclusion
from incident_copilot.remediation.schemas import (
    RecommendationPriority,
    RemediationActionType,
    RemediationRiskAssessment,
    RemediationRiskLevel,
    Reversibility,
)

_ACTION_RISK: dict[
    RemediationActionType,
    tuple[RemediationRiskLevel, Reversibility],
] = {
    RemediationActionType.COLLECT_DIAGNOSTICS: (
        RemediationRiskLevel.LOW,
        Reversibility.REVERSIBLE,
    ),
    RemediationActionType.INSPECT_DEPENDENCY: (
        RemediationRiskLevel.LOW,
        Reversibility.REVERSIBLE,
    ),
    RemediationActionType.MONITOR_SERVICE: (
        RemediationRiskLevel.LOW,
        Reversibility.REVERSIBLE,
    ),
    RemediationActionType.REVIEW_CONFIGURATION: (
        RemediationRiskLevel.LOW,
        Reversibility.REVERSIBLE,
    ),
    RemediationActionType.INCREASE_CAPACITY: (
        RemediationRiskLevel.MEDIUM,
        Reversibility.REVERSIBLE,
    ),
    RemediationActionType.ROLLBACK_DEPLOYMENT: (
        RemediationRiskLevel.HIGH,
        Reversibility.PARTIALLY_REVERSIBLE,
    ),
    RemediationActionType.RESTART_SERVICE: (
        RemediationRiskLevel.HIGH,
        Reversibility.PARTIALLY_REVERSIBLE,
    ),
    RemediationActionType.ADJUST_RESOURCE_LIMITS: (
        RemediationRiskLevel.HIGH,
        Reversibility.PARTIALLY_REVERSIBLE,
    ),
}


_SEVERITY_PRIORITY: dict[str, RecommendationPriority] = {
    "low": RecommendationPriority.LOW,
    "medium": RecommendationPriority.MEDIUM,
    "high": RecommendationPriority.HIGH,
    "critical": RecommendationPriority.URGENT,
}


_ACTION_SAFEGUARDS: dict[RemediationActionType, list[str]] = {
    RemediationActionType.COLLECT_DIAGNOSTICS: [
        "Ensure diagnostic collection does not expose sensitive information.",
    ],
    RemediationActionType.INSPECT_DEPENDENCY: [
        "Verify that inspection does not modify the dependency.",
    ],
    RemediationActionType.MONITOR_SERVICE: [
        "Avoid excessive monitoring overhead.",
    ],
    RemediationActionType.REVIEW_CONFIGURATION: [
        "Review configuration without applying changes.",
    ],
    RemediationActionType.INCREASE_CAPACITY: [
        "Verify available infrastructure capacity.",
        "Check resource quotas and cost implications.",
        "Monitor resource utilization after any approved change.",
    ],
    RemediationActionType.ROLLBACK_DEPLOYMENT: [
        "Verify the previous deployment is available and compatible.",
        "Check database and schema compatibility.",
        "Confirm the rollback procedure and recovery owner.",
    ],
    RemediationActionType.RESTART_SERVICE: [
        "Confirm service dependencies and expected downtime.",
        "Check whether active requests or jobs could be interrupted.",
        "Ensure the service can recover after restart.",
    ],
    RemediationActionType.ADJUST_RESOURCE_LIMITS: [
        "Verify host and container resource constraints.",
        "Check for resource contention with other services.",
        "Record the existing limits before making changes.",
    ],
}


_INCONCLUSIVE_SAFEGUARDS = [
    "RCA is inconclusive; verify the suspected cause before corrective action.",
    "Prefer additional diagnostics before making operational changes.",
]


def _get_incident_severity(
    incident_context: dict[str, Any] | None,
) -> str:
    """Extract a supported severity value from incident context."""
    if incident_context is None:
        return "medium"

    severity = incident_context.get(
        "severity",
        incident_context.get("incident_severity", "medium"),
    )

    if not isinstance(severity, str):
        return "medium"

    normalized = severity.strip().lower()

    if normalized not in _SEVERITY_PRIORITY:
        return "medium"

    return normalized


def _get_priority(
    severity: str,
    rca_conclusion: RCAConclusion,
) -> RecommendationPriority:
    """Determine recommendation priority from incident severity and RCA."""
    priority = _SEVERITY_PRIORITY[severity]

    if (
        rca_conclusion == RCAConclusion.INCONCLUSIVE
        and priority == RecommendationPriority.URGENT
    ):
        return RecommendationPriority.HIGH

    return priority


def assess_recommendation_risk(
    action_type: RemediationActionType,
    rca_conclusion: RCAConclusion,
    incident_context: dict[str, Any] | None = None,
) -> RemediationRiskAssessment:
    """Create a deterministic risk assessment for a remediation action."""
    if not isinstance(action_type, RemediationActionType):
        raise TypeError("action_type must be a RemediationActionType")

    if not isinstance(rca_conclusion, RCAConclusion):
        raise TypeError("rca_conclusion must be an RCAConclusion")

    if incident_context is not None and not isinstance(
        incident_context,
        dict,
    ):
        raise TypeError("incident_context must be a dictionary")

    if action_type not in _ACTION_RISK:
        raise ValueError(
            f"No risk policy is registered for action type: {action_type}"
        )

    risk_level, reversibility = _ACTION_RISK[action_type]
    severity = _get_incident_severity(incident_context)
    priority = _get_priority(severity, rca_conclusion)

    safeguards = list(_ACTION_SAFEGUARDS[action_type])

    if rca_conclusion == RCAConclusion.INCONCLUSIVE:
        safeguards.extend(_INCONCLUSIVE_SAFEGUARDS)

    if rca_conclusion == RCAConclusion.INSUFFICIENT_EVIDENCE:
        safeguards.append(
            "Insufficient RCA evidence: use this recommendation for "
            "diagnostic purposes only."
        )

    impact_description = (
        f"This {action_type.value.replace('_', ' ')} action has "
        f"{risk_level.value} operational risk and is "
        f"{reversibility.value.replace('_', ' ')}."
    )

    risk_rationale = (
        f"Risk was assigned using the predefined policy for "
        f"{action_type.value}. Incident severity is '{severity}'. "
        f"RCA conclusion is '{rca_conclusion.value}'."
    )

    if rca_conclusion == RCAConclusion.INCONCLUSIVE:
        risk_rationale += (
            " Additional safeguards are required because the root cause "
            "has not been established with sufficient certainty."
        )

    if rca_conclusion == RCAConclusion.INSUFFICIENT_EVIDENCE:
        risk_rationale += (
            " Corrective action must not be inferred from insufficient "
            "RCA evidence."
        )

    return RemediationRiskAssessment(
        risk_level=risk_level,
        priority=priority,
        reversibility=reversibility,
        impact_description=impact_description,
        risk_rationale=risk_rationale,
        safeguards=safeguards,
    )
