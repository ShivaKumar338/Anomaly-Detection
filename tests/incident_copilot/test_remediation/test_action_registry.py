import pytest

from incident_copilot.rca.schemas import RCAConclusion
from incident_copilot.remediation.action_registry import (
    ACTION_REGISTRY,
    get_action_definition,
    validate_action_for_rca,
)
from incident_copilot.remediation.schemas import (
    RecommendationCategory,
    RemediationActionType,
)


def test_registry_contains_all_defined_actions():
    assert set(ACTION_REGISTRY) == set(RemediationActionType)


@pytest.mark.parametrize(
    "action_type",
    [
        RemediationActionType.COLLECT_DIAGNOSTICS,
        RemediationActionType.INSPECT_DEPENDENCY,
        RemediationActionType.MONITOR_SERVICE,
        RemediationActionType.REVIEW_CONFIGURATION,
    ],
)
def test_diagnostic_actions_are_allowed_with_insufficient_evidence(
    action_type,
):
    definition = validate_action_for_rca(
        action_type,
        RCAConclusion.INSUFFICIENT_EVIDENCE,
    )

    assert definition.category == RecommendationCategory.DIAGNOSTIC


@pytest.mark.parametrize(
    "action_type",
    [
        RemediationActionType.INCREASE_CAPACITY,
        RemediationActionType.ROLLBACK_DEPLOYMENT,
        RemediationActionType.ADJUST_RESOURCE_LIMITS,
        RemediationActionType.RESTART_SERVICE,
    ],
)
def test_corrective_actions_are_blocked_with_insufficient_evidence(
    action_type,
):
    with pytest.raises(ValueError, match="insufficient"):
        validate_action_for_rca(
            action_type,
            RCAConclusion.INSUFFICIENT_EVIDENCE,
        )


def test_corrective_action_is_allowed_with_likely_conclusion():
    definition = validate_action_for_rca(
        RemediationActionType.RESTART_SERVICE,
        RCAConclusion.LIKELY,
    )

    assert definition.category == RecommendationCategory.CORRECTIVE


def test_corrective_action_is_allowed_with_inconclusive_conclusion():
    definition = validate_action_for_rca(
        RemediationActionType.RESTART_SERVICE,
        RCAConclusion.INCONCLUSIVE,
    )

    assert definition.category == RecommendationCategory.CORRECTIVE


def test_invalid_action_type_raises_type_error():
    with pytest.raises(TypeError, match="RemediationActionType"):
        get_action_definition("restart_service")


def test_invalid_rca_conclusion_raises_type_error():
    with pytest.raises(TypeError, match="RCAConclusion"):
        validate_action_for_rca(
            RemediationActionType.RESTART_SERVICE,
            "likely",
        )


def test_unregistered_action_raises_value_error():
    class UnsupportedAction:
        value = "unsupported"

    with pytest.raises(TypeError):
        get_action_definition(UnsupportedAction())