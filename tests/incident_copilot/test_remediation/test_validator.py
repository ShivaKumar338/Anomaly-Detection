
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from incident_copilot.rca.schemas import (
    EvidenceReference,
    RCAConclusion,
)
from incident_copilot.remediation.schemas import (
    RecommendationCategory,
    RecommendationPriority,
    RemediationActionType,
    RemediationRecommendation,
    RemediationRiskAssessment,
    RemediationRiskLevel,
    Reversibility,
    RollbackPlan,
)
from incident_copilot.remediation.validator import validate_recommendations


def _make_evidence() -> EvidenceReference:
    return EvidenceReference(
        source="telemetry_records",
        evidence_path="telemetry.cpu_usage",
        observation="CPU usage exceeded the configured threshold.",
        observed_at=datetime(2027, 1, 1, tzinfo=UTC),
    )


def _make_recommendation(
    *,
    action_type: RemediationActionType = RemediationActionType.INCREASE_CAPACITY,
    category: RecommendationCategory = RecommendationCategory.CORRECTIVE,
    evidence: list[EvidenceReference] | None = None,
    priority: RecommendationPriority = RecommendationPriority.HIGH,
    rollback_available: bool = True,
    recommendation_id: str | None = None,
) -> RemediationRecommendation:
    if evidence is None:
        evidence = [_make_evidence()]

    return RemediationRecommendation(
        recommendation_id=recommendation_id or str(uuid4()),
        action_type=action_type,
        category=category,
        title="Increase service capacity",
        description="Consider increasing available service capacity.",
        rationale="The RCA evidence indicates resource pressure.",
        supporting_evidence=evidence,
        prerequisites=["Confirm available capacity."],
        expected_outcome="Reduce resource pressure.",
        risk_assessment=RemediationRiskAssessment(
            risk_level=RemediationRiskLevel.MEDIUM,
            priority=priority,
            reversibility=Reversibility.REVERSIBLE,
            impact_description="May increase infrastructure resource usage.",
            risk_rationale="Predefined deterministic risk policy.",
            safeguards=["Verify capacity and resource quotas."],
        ),
        rollback_plan=RollbackPlan(
            available=rollback_available,
            steps=["Restore the previous capacity configuration."]
            if rollback_available
            else [],
            trigger_conditions=["Unexpected resource pressure."]
            if rollback_available
            else [],
            recovery_notes="Restore the recorded configuration."
            if rollback_available
            else "No rollback plan is available.",
        ),
    )


def test_valid_corrective_recommendation_is_accepted():
    recommendation = _make_recommendation()

    valid, errors = validate_recommendations(
        [recommendation],
        RCAConclusion.LIKELY,
    )

    assert valid == [recommendation]
    assert errors == []


def test_diagnostic_recommendation_without_evidence_is_accepted():
    recommendation = _make_recommendation(
        action_type=RemediationActionType.COLLECT_DIAGNOSTICS,
        category=RecommendationCategory.DIAGNOSTIC,
        evidence=[],
        rollback_available=False,
    )

    valid, errors = validate_recommendations(
        [recommendation],
        RCAConclusion.INSUFFICIENT_EVIDENCE,
    )

    assert valid == [recommendation]
    assert errors == []


def test_insufficient_evidence_rejects_corrective_recommendation():
    recommendation = _make_recommendation()

    valid, errors = validate_recommendations(
        [recommendation],
        RCAConclusion.INSUFFICIENT_EVIDENCE,
    )

    assert valid == []
    assert any("insufficient RCA evidence" in error for error in errors)


def test_corrective_recommendation_without_evidence_is_rejected():
    recommendation = _make_recommendation(evidence=[])

    valid, errors = validate_recommendations(
        [recommendation],
        RCAConclusion.LIKELY,
    )

    assert valid == []
    assert any("requires supporting RCA evidence" in error for error in errors)


def test_category_mismatch_is_rejected():
    recommendation = _make_recommendation(
        category=RecommendationCategory.DIAGNOSTIC,
    )

    valid, errors = validate_recommendations(
        [recommendation],
        RCAConclusion.LIKELY,
    )

    assert valid == []
    assert any("category does not match" in error for error in errors)


def test_duplicate_recommendation_id_is_rejected():
    recommendation_id = str(uuid4())
    first = _make_recommendation(recommendation_id=recommendation_id)
    second = _make_recommendation(recommendation_id=recommendation_id)

    valid, errors = validate_recommendations(
        [first, second],
        RCAConclusion.LIKELY,
    )

    assert valid == [first]
    assert any("duplicate recommendation ID" in error for error in errors)


def test_duplicate_action_type_is_rejected():
    first = _make_recommendation()
    second = _make_recommendation()

    valid, errors = validate_recommendations(
        [first, second],
        RCAConclusion.LIKELY,
    )

    assert valid == [first]
    assert any("duplicate action type" in error for error in errors)


def test_inconclusive_rca_rejects_urgent_recommendation():
    recommendation = _make_recommendation(
        priority=RecommendationPriority.URGENT,
    )

    valid, errors = validate_recommendations(
        [recommendation],
        RCAConclusion.INCONCLUSIVE,
    )

    assert valid == []
    assert any("urgent priority is not allowed" in error for error in errors)


def test_inconclusive_rca_accepts_non_urgent_recommendation():
    recommendation = _make_recommendation(
        priority=RecommendationPriority.HIGH,
    )

    valid, errors = validate_recommendations(
        [recommendation],
        RCAConclusion.INCONCLUSIVE,
    )

    assert valid == [recommendation]
    assert errors == []


def test_corrective_action_without_rollback_plan_is_rejected():
    recommendation = _make_recommendation(
        rollback_available=False,
    )

    valid, errors = validate_recommendations(
        [recommendation],
        RCAConclusion.LIKELY,
    )

    assert valid == []
    assert any("requires an available rollback plan" in error for error in errors)


def test_invalid_recommendation_object_is_rejected():
    valid, errors = validate_recommendations(
        ["invalid"],
        RCAConclusion.LIKELY,
    )

    assert valid == []
    assert any("invalid recommendation object" in error for error in errors)


def test_invalid_rca_conclusion_raises_type_error():
    with pytest.raises(
        TypeError,
        match="rca_conclusion must be an RCAConclusion",
    ):
        validate_recommendations([], "likely")


def test_string_recommendations_raise_type_error():
    with pytest.raises(
        TypeError,
        match="recommendations must be an iterable",
    ):
        validate_recommendations("invalid", RCAConclusion.LIKELY)


def test_non_iterable_recommendations_raise_type_error():
    with pytest.raises(
        TypeError,
        match="recommendations must be an iterable",
    ):
        validate_recommendations(None, RCAConclusion.LIKELY)
