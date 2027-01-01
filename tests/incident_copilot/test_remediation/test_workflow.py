
from datetime import UTC, datetime

from incident_copilot.rca.schemas import (
    EvidenceReference,
    RCAConclusion,
    RCAReport,
    RootCauseHypothesis,
)
from incident_copilot.remediation import workflow as workflow_module
from incident_copilot.remediation.schemas import (
    RecommendationCategory,
    RecommendationPriority,
    RemediationActionType,
    RemediationPlanStatus,
    RemediationRiskLevel,
    Reversibility,
)


def create_rca_report(
    conclusion: RCAConclusion = RCAConclusion.LIKELY,
) -> RCAReport:
    """Build a valid RCA report for remediation workflow tests."""
    evidence = EvidenceReference(
        source="telemetry_records",
        evidence_path="metrics.cpu",
        observation="CPU utilization remained above 95%.",
        observed_at=datetime.now(UTC),
    )

    hypothesis = RootCauseHypothesis(
        hypothesis_id="hypothesis-1",
        title="Sustained CPU utilization",
        explanation="The service experienced sustained CPU pressure.",
        supporting_evidence=(
            [evidence]
            if conclusion != RCAConclusion.INSUFFICIENT_EVIDENCE
            else []
        ),
        confidence_estimate=(
            0.9 if conclusion == RCAConclusion.LIKELY else 0.4
        ),
        confidence_level=(
            "high" if conclusion == RCAConclusion.LIKELY else "low"
        ),
    )

    return RCAReport(
        incident_id="incident-test-001",
        conclusion=conclusion,
        summary="Test incident RCA summary.",
        hypotheses=[hypothesis],
        selected_hypothesis_id=(
            "hypothesis-1"
            if conclusion == RCAConclusion.LIKELY
            else None
        ),
        limitations=[],
    )


def create_initial_state(
    report: RCAReport,
) -> dict:
    """Create the complete initial LangGraph state."""
    return {
        "rca_report": report,
        "incident_id": report.incident_id,
        "incident_context": {"severity": "high"},
        "candidate_recommendations": [],
        "recommendations": [],
        "validation_errors": [],
        "limitations": [],
        "remediation_status": "pending",
        "remediation_plan": None,
        "errors": [],
    }


def create_corrective_candidate(
    report: RCAReport,
) -> dict:
    """Create a valid corrective recommendation candidate."""
    evidence = report.hypotheses[0].supporting_evidence[0]

    return {
        "action_type": RemediationActionType.RESTART_SERVICE,
        "category": RecommendationCategory.CORRECTIVE,
        "title": "Consider restarting the affected service",
        "description": (
            "Plan a controlled service restart after verifying "
            "service dependencies and operational impact."
        ),
        "rationale": (
            "The RCA identified sustained CPU pressure as a "
            "potential contributor to the incident."
        ),
        "supporting_evidence": [evidence],
        "prerequisites": [
            "Verify service health and dependencies.",
            "Obtain operational approval.",
        ],
        "expected_outcome": (
            "The service may recover if the CPU pressure is transient."
        ),
    }


def create_workflow():
    """Create a compiled remediation workflow."""
    return workflow_module.create_remediation_workflow()


def test_workflow_compiles():
    """The remediation graph should compile successfully."""
    workflow = create_workflow()

    assert workflow is not None


def test_likely_rca_produces_ready_remediation_plan(monkeypatch):
    """A supported likely RCA should produce a validated plan."""
    report = create_rca_report(RCAConclusion.LIKELY)
    candidate = create_corrective_candidate(report)

    monkeypatch.setattr(
        workflow_module,
        "generate_recommendation_candidates",
        lambda report, context: ([candidate], []),
    )

    result = create_workflow().invoke(create_initial_state(report))

    plan = result["remediation_plan"]

    assert plan is not None
    assert plan.incident_id == report.incident_id
    assert plan.rca_conclusion == RCAConclusion.LIKELY
    assert plan.status == RemediationPlanStatus.READY
    assert len(plan.recommendations) == 1

    recommendation = plan.recommendations[0]

    assert recommendation.action_type == (
        RemediationActionType.RESTART_SERVICE
    )
    assert recommendation.category == RecommendationCategory.CORRECTIVE
    assert recommendation.supporting_evidence

    assert recommendation.risk_assessment.risk_level == (
        RemediationRiskLevel.HIGH
    )
    assert recommendation.risk_assessment.reversibility == (
        Reversibility.PARTIALLY_REVERSIBLE
    )

    assert recommendation.rollback_plan.available
    assert recommendation.rollback_plan.steps

    assert result["remediation_status"] == "completed"
    assert result["errors"] == []


def test_insufficient_evidence_produces_diagnostic_only_plan():
    """Insufficient RCA evidence must use deterministic diagnostics."""
    report = create_rca_report(
        RCAConclusion.INSUFFICIENT_EVIDENCE
    )

    result = create_workflow().invoke(create_initial_state(report))

    plan = result["remediation_plan"]

    assert plan is not None
    assert plan.status == RemediationPlanStatus.DIAGNOSTIC_ONLY
    assert plan.rca_conclusion == RCAConclusion.INSUFFICIENT_EVIDENCE
    assert plan.recommendations

    assert all(
        item.category == RecommendationCategory.DIAGNOSTIC
        for item in plan.recommendations
    )

    assert result["remediation_status"] == "completed"
    assert result["errors"] == []


def test_inconclusive_rca_caps_priority_and_adds_safeguards(
    monkeypatch,
):
    """An inconclusive RCA must not receive urgent recommendation priority."""
    report = create_rca_report(RCAConclusion.INCONCLUSIVE)
    candidate = create_corrective_candidate(report)

    monkeypatch.setattr(
        workflow_module,
        "generate_recommendation_candidates",
        lambda report, context: ([candidate], []),
    )

    initial_state = create_initial_state(report)
    initial_state["incident_context"] = {"severity": "critical"}

    result = create_workflow().invoke(initial_state)

    plan = result["remediation_plan"]

    assert plan.status == RemediationPlanStatus.READY
    assert plan.rca_conclusion == RCAConclusion.INCONCLUSIVE

    recommendation = plan.recommendations[0]

    assert recommendation.risk_assessment.priority == (
        RecommendationPriority.HIGH
    )
    assert recommendation.risk_assessment.priority != (
        RecommendationPriority.URGENT
    )
    assert recommendation.risk_assessment.safeguards

    assert result["remediation_status"] == "completed"


def test_generation_failure_produces_blocked_plan(monkeypatch):
    """An LLM/provider failure must fail closed."""

    def raise_generation_error(*args, **kwargs):
        raise RuntimeError("Simulated recommendation provider failure")

    monkeypatch.setattr(
        workflow_module,
        "generate_recommendation_candidates",
        raise_generation_error,
    )

    report = create_rca_report()
    result = create_workflow().invoke(create_initial_state(report))

    plan = result["remediation_plan"]

    assert plan is not None
    assert plan.status == RemediationPlanStatus.BLOCKED
    assert plan.recommendations == []

    assert result["remediation_status"] == "failed"
    assert any(
        "Recommendation generation failed" in error
        for error in result["errors"]
    )


def test_invalid_candidate_produces_blocked_plan(monkeypatch):
    """An invalid action must not become a remediation recommendation."""
    report = create_rca_report()

    invalid_candidate = {
        "action_type": "execute_arbitrary_command",
        "category": RecommendationCategory.CORRECTIVE,
        "title": "Invalid action",
        "description": "This action is not registered.",
        "rationale": "Invalid candidate test.",
        "supporting_evidence": (
            report.hypotheses[0].supporting_evidence
        ),
        "prerequisites": [],
        "expected_outcome": "No outcome.",
    }

    monkeypatch.setattr(
        workflow_module,
        "generate_recommendation_candidates",
        lambda report, context: ([invalid_candidate], []),
    )

    result = create_workflow().invoke(create_initial_state(report))

    plan = result["remediation_plan"]

    assert plan.status == RemediationPlanStatus.BLOCKED
    assert plan.recommendations == []
    assert result["errors"]
    assert result["remediation_status"] == "failed"


def test_workflow_only_returns_recommendations_and_never_executes_actions(
    monkeypatch,
):
    """The Phase 5 workflow must only produce a plan."""
    report = create_rca_report()
    candidate = create_corrective_candidate(report)

    generation_calls = []

    def mock_generation(report, context):
        generation_calls.append(True)
        return [candidate], []

    monkeypatch.setattr(
        workflow_module,
        "generate_recommendation_candidates",
        mock_generation,
    )

    result = create_workflow().invoke(create_initial_state(report))

    assert generation_calls == [True]
    assert result["remediation_plan"].status == (
        RemediationPlanStatus.READY
    )

    # The workflow returns a recommendation plan, not an execution result.
    assert "execution_result" not in result
    assert "executed_actions" not in result
