
import pytest
from pydantic import ValidationError

from incident_copilot.rca.schemas import RCAConclusion
from incident_copilot.remediation.schemas import (
    RecommendationCategory,
    RecommendationPriority,
    RemediationActionType,
    RemediationPlan,
    RemediationPlanStatus,
    RemediationRecommendation,
    RemediationRiskAssessment,
    RemediationRiskLevel,
    Reversibility,
    RollbackPlan,
)


def test_diagnostic_only_plan_rejects_corrective_recommendations():
    recommendation = RemediationRecommendation(
        action_type=RemediationActionType.INCREASE_CAPACITY,
        category=RecommendationCategory.CORRECTIVE,
        title="Increase service capacity",
        description="Increase available service capacity.",
        rationale="The service may require additional capacity.",
        expected_outcome="Improve service capacity.",
        risk_assessment=RemediationRiskAssessment(
            risk_level=RemediationRiskLevel.MEDIUM,
            priority=RecommendationPriority.MEDIUM,
            reversibility=Reversibility.REVERSIBLE,
            impact_description="Additional resource usage.",
            risk_rationale="Capacity changes may affect resource consumption.",
        ),
        rollback_plan=RollbackPlan(
            available=True,
            steps=["Restore the previous capacity configuration."],
            trigger_conditions=["The change causes service degradation."],
            recovery_notes="Restore the previous capacity settings.",
        ),
    )

    with pytest.raises(
        ValidationError,
        match="Diagnostic-only plans can contain diagnostic recommendations only",
    ):
        RemediationPlan(
            incident_id="test-incident",
            rca_conclusion=RCAConclusion.LIKELY,
            status=RemediationPlanStatus.DIAGNOSTIC_ONLY,
            recommendations=[recommendation],
        )
