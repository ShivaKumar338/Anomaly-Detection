
import pytest

from incident_copilot.remediation.rollback_planner import (
    create_rollback_plan,
)
from incident_copilot.remediation.schemas import (
    RecommendationCategory,
    RemediationActionType,
)


@pytest.mark.parametrize(
    "action_type",
    [
        RemediationActionType.INCREASE_CAPACITY,
        RemediationActionType.ROLLBACK_DEPLOYMENT,
        RemediationActionType.RESTART_SERVICE,
        RemediationActionType.ADJUST_RESOURCE_LIMITS,
    ],
)
def test_corrective_actions_have_rollback_plans(action_type):
    plan = create_rollback_plan(
        action_type,
        RecommendationCategory.CORRECTIVE,
    )

    assert plan.available is True
    assert len(plan.steps) >= 2
    assert plan.trigger_conditions
    assert plan.recovery_notes


@pytest.mark.parametrize(
    "action_type",
    [
        RemediationActionType.COLLECT_DIAGNOSTICS,
        RemediationActionType.INSPECT_DEPENDENCY,
        RemediationActionType.MONITOR_SERVICE,
        RemediationActionType.REVIEW_CONFIGURATION,
    ],
)
def test_diagnostic_actions_do_not_require_rollback(action_type):
    plan = create_rollback_plan(
        action_type,
        RecommendationCategory.DIAGNOSTIC,
    )

    assert plan.available is False
    assert plan.steps == []
    assert plan.trigger_conditions == []
    assert plan.recovery_notes


def test_rollback_plan_lists_are_independent():
    first = create_rollback_plan(
        RemediationActionType.RESTART_SERVICE,
        RecommendationCategory.CORRECTIVE,
    )
    second = create_rollback_plan(
        RemediationActionType.RESTART_SERVICE,
        RecommendationCategory.CORRECTIVE,
    )

    first.steps.append("Temporary test step.")
    first.trigger_conditions.append("Temporary test trigger.")

    assert "Temporary test step." not in second.steps
    assert "Temporary test trigger." not in second.trigger_conditions


def test_action_category_mismatch_is_rejected():
    with pytest.raises(ValueError, match="category does not match"):
        create_rollback_plan(
            RemediationActionType.RESTART_SERVICE,
            RecommendationCategory.DIAGNOSTIC,
        )


def test_invalid_action_type_is_rejected():
    with pytest.raises(TypeError, match="action_type"):
        create_rollback_plan(
            "restart_service",
            RecommendationCategory.CORRECTIVE,
        )


def test_invalid_category_is_rejected():
    with pytest.raises(TypeError, match="category"):
        create_rollback_plan(
            RemediationActionType.RESTART_SERVICE,
            "corrective",
        )
