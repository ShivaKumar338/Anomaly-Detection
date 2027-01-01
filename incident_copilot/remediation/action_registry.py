
from dataclasses import dataclass

from incident_copilot.rca.schemas import RCAConclusion
from incident_copilot.remediation.schemas import (
    RecommendationCategory,
    RemediationActionType,
)


@dataclass(frozen=True)
class ActionDefinition:
    """Metadata describing a permitted remediation action."""

    action_type: RemediationActionType
    category: RecommendationCategory
    description: str
    requires_supporting_evidence: bool
    requires_rollback_plan: bool


ACTION_REGISTRY: dict[
    RemediationActionType,
    ActionDefinition,
] = {
    RemediationActionType.COLLECT_DIAGNOSTICS: ActionDefinition(
        action_type=RemediationActionType.COLLECT_DIAGNOSTICS,
        category=RecommendationCategory.DIAGNOSTIC,
        description="Collect additional diagnostic information.",
        requires_supporting_evidence=False,
        requires_rollback_plan=False,
    ),
    RemediationActionType.INSPECT_DEPENDENCY: ActionDefinition(
        action_type=RemediationActionType.INSPECT_DEPENDENCY,
        category=RecommendationCategory.DIAGNOSTIC,
        description="Inspect dependencies and their health.",
        requires_supporting_evidence=False,
        requires_rollback_plan=False,
    ),
    RemediationActionType.MONITOR_SERVICE: ActionDefinition(
        action_type=RemediationActionType.MONITOR_SERVICE,
        category=RecommendationCategory.DIAGNOSTIC,
        description="Monitor service health and telemetry.",
        requires_supporting_evidence=False,
        requires_rollback_plan=False,
    ),
    RemediationActionType.REVIEW_CONFIGURATION: ActionDefinition(
        action_type=RemediationActionType.REVIEW_CONFIGURATION,
        category=RecommendationCategory.DIAGNOSTIC,
        description="Review configuration without modifying it.",
        requires_supporting_evidence=False,
        requires_rollback_plan=False,
    ),
    RemediationActionType.INCREASE_CAPACITY: ActionDefinition(
        action_type=RemediationActionType.INCREASE_CAPACITY,
        category=RecommendationCategory.CORRECTIVE,
        description="Recommend increasing available service capacity.",
        requires_supporting_evidence=True,
        requires_rollback_plan=True,
    ),
    RemediationActionType.ROLLBACK_DEPLOYMENT: ActionDefinition(
        action_type=RemediationActionType.ROLLBACK_DEPLOYMENT,
        category=RecommendationCategory.CORRECTIVE,
        description="Recommend reverting a problematic deployment.",
        requires_supporting_evidence=True,
        requires_rollback_plan=True,
    ),
    RemediationActionType.ADJUST_RESOURCE_LIMITS: ActionDefinition(
        action_type=RemediationActionType.ADJUST_RESOURCE_LIMITS,
        category=RecommendationCategory.CORRECTIVE,
        description="Recommend reviewing and adjusting resource limits.",
        requires_supporting_evidence=True,
        requires_rollback_plan=True,
    ),
    RemediationActionType.RESTART_SERVICE: ActionDefinition(
        action_type=RemediationActionType.RESTART_SERVICE,
        category=RecommendationCategory.CORRECTIVE,
        description="Recommend a controlled service restart.",
        requires_supporting_evidence=True,
        requires_rollback_plan=True,
    ),
}


def get_action_definition(
    action_type: RemediationActionType,
) -> ActionDefinition:
    """Return a registered action or reject unsupported actions."""

    if not isinstance(action_type, RemediationActionType):
        raise TypeError(
            "action_type must be a RemediationActionType."
        )

    definition = ACTION_REGISTRY.get(action_type)

    if definition is None:
        raise ValueError(
            f"Action type '{action_type.value}' is not registered."
        )

    return definition


def validate_action_for_rca(
    action_type: RemediationActionType,
    conclusion: RCAConclusion,
) -> ActionDefinition:
    """Validate whether an action is permitted for the RCA conclusion."""

    if not isinstance(conclusion, RCAConclusion):
        raise TypeError(
            "conclusion must be an RCAConclusion."
        )

    definition = get_action_definition(action_type)

    if (
        conclusion == RCAConclusion.INSUFFICIENT_EVIDENCE
        and definition.category != RecommendationCategory.DIAGNOSTIC
    ):
        raise ValueError(
            "Corrective actions are not permitted when RCA evidence "
            "is insufficient."
        )

    return definition
