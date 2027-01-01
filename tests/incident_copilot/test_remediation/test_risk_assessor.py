
import pytest

from incident_copilot.rca.schemas import RCAConclusion
from incident_copilot.remediation.risk_assessor import (
    assess_recommendation_risk,
)
from incident_copilot.remediation.schemas import (
    RecommendationPriority,
    RemediationActionType,
    RemediationRiskLevel,
    Reversibility,
)


@pytest.mark.parametrize(
    ("action_type", "expected_risk", "expected_reversibility"),
    [
        (
            RemediationActionType.COLLECT_DIAGNOSTICS,
            RemediationRiskLevel.LOW,
            Reversibility.REVERSIBLE,
        ),
        (
            RemediationActionType.INSPECT_DEPENDENCY,
            RemediationRiskLevel.LOW,
            Reversibility.REVERSIBLE,
        ),
        (
            RemediationActionType.MONITOR_SERVICE,
            RemediationRiskLevel.LOW,
            Reversibility.REVERSIBLE,
        ),
        (
            RemediationActionType.REVIEW_CONFIGURATION,
            RemediationRiskLevel.LOW,
            Reversibility.REVERSIBLE,
        ),
        (
            RemediationActionType.INCREASE_CAPACITY,
            RemediationRiskLevel.MEDIUM,
            Reversibility.REVERSIBLE,
        ),
        (
            RemediationActionType.ROLLBACK_DEPLOYMENT,
            RemediationRiskLevel.HIGH,
            Reversibility.PARTIALLY_REVERSIBLE,
        ),
        (
            RemediationActionType.RESTART_SERVICE,
            RemediationRiskLevel.HIGH,
            Reversibility.PARTIALLY_REVERSIBLE,
        ),
        (
            RemediationActionType.ADJUST_RESOURCE_LIMITS,
            RemediationRiskLevel.HIGH,
            Reversibility.PARTIALLY_REVERSIBLE,
        ),
    ],
)
def test_action_risk_and_reversibility(
    action_type,
    expected_risk,
    expected_reversibility,
):
    assessment = assess_recommendation_risk(
        action_type=action_type,
        rca_conclusion=RCAConclusion.LIKELY,
    )

    assert assessment.risk_level == expected_risk
    assert assessment.reversibility == expected_reversibility


@pytest.mark.parametrize(
    ("severity", "expected_priority"),
    [
        ("low", RecommendationPriority.LOW),
        ("medium", RecommendationPriority.MEDIUM),
        ("high", RecommendationPriority.HIGH),
        ("critical", RecommendationPriority.URGENT),
    ],
)
def test_priority_matches_incident_severity(
    severity,
    expected_priority,
):
    assessment = assess_recommendation_risk(
        action_type=RemediationActionType.MONITOR_SERVICE,
        rca_conclusion=RCAConclusion.LIKELY,
        incident_context={"severity": severity},
    )

    assert assessment.priority == expected_priority


def test_incident_severity_supports_incident_severity_key():
    assessment = assess_recommendation_risk(
        action_type=RemediationActionType.MONITOR_SERVICE,
        rca_conclusion=RCAConclusion.LIKELY,
        incident_context={"incident_severity": "high"},
    )

    assert assessment.priority == RecommendationPriority.HIGH


def test_unknown_incident_severity_defaults_to_medium():
    assessment = assess_recommendation_risk(
        action_type=RemediationActionType.MONITOR_SERVICE,
        rca_conclusion=RCAConclusion.LIKELY,
        incident_context={"severity": "unknown"},
    )

    assert assessment.priority == RecommendationPriority.MEDIUM


def test_missing_incident_context_defaults_to_medium():
    assessment = assess_recommendation_risk(
        action_type=RemediationActionType.MONITOR_SERVICE,
        rca_conclusion=RCAConclusion.LIKELY,
    )

    assert assessment.priority == RecommendationPriority.MEDIUM


def test_inconclusive_rca_caps_urgent_priority_at_high():
    assessment = assess_recommendation_risk(
        action_type=RemediationActionType.MONITOR_SERVICE,
        rca_conclusion=RCAConclusion.INCONCLUSIVE,
        incident_context={"severity": "critical"},
    )

    assert assessment.priority == RecommendationPriority.HIGH


def test_inconclusive_rca_adds_safeguards():
    assessment = assess_recommendation_risk(
        action_type=RemediationActionType.RESTART_SERVICE,
        rca_conclusion=RCAConclusion.INCONCLUSIVE,
    )

    assert any(
        "RCA is inconclusive" in safeguard
        for safeguard in assessment.safeguards
    )
    assert any(
        "additional diagnostics" in safeguard
        for safeguard in assessment.safeguards
    )


def test_insufficient_evidence_adds_diagnostic_safeguard():
    assessment = assess_recommendation_risk(
        action_type=RemediationActionType.COLLECT_DIAGNOSTICS,
        rca_conclusion=RCAConclusion.INSUFFICIENT_EVIDENCE,
    )

    assert any(
        "diagnostic purposes only" in safeguard
        for safeguard in assessment.safeguards
    )


def test_assessment_contains_impact_and_rationale():
    assessment = assess_recommendation_risk(
        action_type=RemediationActionType.INCREASE_CAPACITY,
        rca_conclusion=RCAConclusion.LIKELY,
    )

    assert assessment.impact_description
    assert "increase_capacity" in assessment.risk_rationale
    assert "medium" in assessment.risk_rationale


def test_invalid_action_type_raises_type_error():
    with pytest.raises(
        TypeError,
        match="action_type must be a RemediationActionType",
    ):
        assess_recommendation_risk(
            action_type="restart_service",
            rca_conclusion=RCAConclusion.LIKELY,
        )


def test_invalid_rca_conclusion_raises_type_error():
    with pytest.raises(
        TypeError,
        match="rca_conclusion must be an RCAConclusion",
    ):
        assess_recommendation_risk(
            action_type=RemediationActionType.MONITOR_SERVICE,
            rca_conclusion="likely",
        )


def test_invalid_incident_context_raises_type_error():
    with pytest.raises(
        TypeError,
        match="incident_context must be a dictionary",
    ):
        assess_recommendation_risk(
            action_type=RemediationActionType.MONITOR_SERVICE,
            rca_conclusion=RCAConclusion.LIKELY,
            incident_context="critical",
        )
