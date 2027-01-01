
from incident_copilot.remediation.action_registry import (
    get_action_definition,
)
from incident_copilot.remediation.schemas import (
    RecommendationCategory,
    RemediationActionType,
    RollbackPlan,
)

_ROLLBACK_POLICIES: dict[
    RemediationActionType,
    tuple[list[str], list[str], str],
] = {
    RemediationActionType.INCREASE_CAPACITY: (
        [
            "Record the current capacity configuration.",
            "Restore the previous capacity settings if the change causes issues.",
            "Verify resource utilization returns to an acceptable range.",
        ],
        [
            "Resource utilization increases unexpectedly.",
            "Service performance deteriorates after the capacity change.",
            "Infrastructure cost or quota limits are exceeded.",
        ],
        "Restore the recorded capacity configuration and verify service stability.",
    ),
    RemediationActionType.ROLLBACK_DEPLOYMENT: (
        [
            "Record the currently deployed version and configuration.",
            "Restore the previously stable deployment version.",
            "Verify application health and dependency compatibility.",
        ],
        [
            "The rollback introduces new application errors.",
            "The previous deployment cannot operate with the current data schema.",
            "Service health does not recover after rollback.",
        ],
        "Preserve deployment records and escalate if the previous version cannot be restored safely.",
    ),
    RemediationActionType.RESTART_SERVICE: (
        [
            "Record the service state and relevant diagnostic information.",
            "Allow the service to complete its approved restart procedure.",
            "Verify service health and dependent components.",
        ],
        [
            "The service fails to become healthy after restart.",
            "Dependent services become unavailable.",
            "Repeated restart attempts are required.",
        ],
        "Stop repeated restart attempts and investigate service dependencies and startup failures.",
    ),
    RemediationActionType.ADJUST_RESOURCE_LIMITS: (
        [
            "Record the existing resource limits.",
            "Restore the previously recorded resource limits if the change causes instability.",
            "Verify resource allocation and service health.",
        ],
        [
            "The service becomes unstable after the limit adjustment.",
            "Resource contention increases.",
            "Other workloads experience resource starvation.",
        ],
        "Restore the previous resource limits and investigate resource contention.",
    ),
}


def create_rollback_plan(
    action_type: RemediationActionType,
    category: RecommendationCategory,
) -> RollbackPlan:
    """Create a deterministic rollback plan for a recommendation."""
    if not isinstance(action_type, RemediationActionType):
        raise TypeError("action_type must be a RemediationActionType")

    if not isinstance(category, RecommendationCategory):
        raise TypeError("category must be a RecommendationCategory")

    definition = get_action_definition(action_type)

    if category != definition.category:
        raise ValueError(
            "category does not match the registered action category"
        )

    if category == RecommendationCategory.DIAGNOSTIC:
        return RollbackPlan(
            available=False,
            steps=[],
            trigger_conditions=[],
            recovery_notes="No rollback is required for diagnostic actions.",
        )

    if not definition.requires_rollback_plan:
        return RollbackPlan(
            available=False,
            steps=[],
            trigger_conditions=[],
            recovery_notes="No rollback procedure is defined for this action.",
        )

    policy = _ROLLBACK_POLICIES.get(action_type)

    if policy is None:
        raise ValueError(
            f"No rollback policy is registered for action type: {action_type.value}"
        )

    steps, trigger_conditions, recovery_notes = policy

    return RollbackPlan(
        available=True,
        steps=list(steps),
        trigger_conditions=list(trigger_conditions),
        recovery_notes=recovery_notes,
    )
