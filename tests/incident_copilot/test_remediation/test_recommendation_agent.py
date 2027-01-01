
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

from incident_copilot.rca.schemas import (
    EvidenceReference,
    RCAConclusion,
    RCAReport,
    RootCauseHypothesis,
)
from incident_copilot.remediation.recommendation_agent import (
    _build_evidence_registry,
    _resolve_candidate,
    generate_recommendation_candidates,
)
from incident_copilot.remediation.schemas import (
    CandidateRecommendation,
    CandidateRecommendationOutput,
    RemediationActionType,
)


def _make_evidence(
    *,
    path: str = "telemetry.cpu_usage",
    observation: str = "CPU usage exceeded threshold.",
) -> EvidenceReference:
    return EvidenceReference(
        source="telemetry_records",
        evidence_path=path,
        observation=observation,
        observed_at=datetime(2027, 1, 1, tzinfo=UTC),
    )


def _make_hypothesis(
    *,
    supporting_evidence: list[EvidenceReference] | None = None,
    contradicting_evidence: list[EvidenceReference] | None = None,
) -> RootCauseHypothesis:
    return RootCauseHypothesis(
        hypothesis_id="hypothesis-1",
        title="Resource exhaustion",
        explanation="CPU utilization may have contributed to the incident.",
        supporting_evidence=supporting_evidence or [],
        contradicting_evidence=contradicting_evidence or [],
        missing_evidence=[],
        confidence_estimate=0.85,
        confidence_level="high",
    )


def _make_report(
    *,
    conclusion: RCAConclusion = RCAConclusion.LIKELY,
    hypotheses: list[RootCauseHypothesis] | None = None,
) -> RCAReport:
    if hypotheses is None:
        hypotheses = [_make_hypothesis()]

    return RCAReport(
        incident_id="incident-test-001",
        conclusion=conclusion,
        summary="The incident may be related to resource exhaustion.",
        hypotheses=hypotheses,
        selected_hypothesis_id=hypotheses[0].hypothesis_id,
        limitations=[],
        generated_at=datetime(2027, 1, 1, tzinfo=UTC),
    )


def _make_candidate(
    *,
    action_type: RemediationActionType = (
        RemediationActionType.INCREASE_CAPACITY
    ),
    evidence_ids: list[str] | None = None,
) -> CandidateRecommendation:
    if evidence_ids is None:
        evidence_ids = ["E1"]

    return CandidateRecommendation(
        action_type=action_type,
        title="Increase service capacity",
        description="Consider increasing available service capacity.",
        rationale="The supporting RCA evidence indicates resource pressure.",
        supporting_evidence_ids=evidence_ids,
        prerequisites=["Confirm available capacity."],
        expected_outcome="Reduce resource pressure.",
    )


def _mock_llm_output(
    output: CandidateRecommendationOutput,
) -> MagicMock:
    structured_llm = MagicMock()
    structured_llm.invoke.return_value = output

    llm = MagicMock()
    llm.bind.return_value = llm
    llm.with_structured_output.return_value = structured_llm

    return llm


def test_evidence_registry_uses_only_supporting_evidence():
    supporting = _make_evidence()
    contradicting = _make_evidence(
        path="telemetry.memory_usage",
        observation="Memory usage remained normal.",
    )

    report = _make_report(
        hypotheses=[
            _make_hypothesis(
                supporting_evidence=[supporting],
                contradicting_evidence=[contradicting],
            )
        ]
    )

    registry, compact_evidence = _build_evidence_registry(report)

    assert len(registry) == 1
    assert registry["E1"] == supporting
    assert len(compact_evidence) == 1
    assert compact_evidence[0]["id"] == "E1"


def test_evidence_registry_deduplicates_supporting_evidence():
    evidence = _make_evidence()

    second_hypothesis = RootCauseHypothesis(
        hypothesis_id="hypothesis-2",
        title="Alternative explanation",
        explanation="Alternative explanation.",
        supporting_evidence=[evidence],
        contradicting_evidence=[],
        missing_evidence=[],
        confidence_estimate=0.5,
        confidence_level="medium",
    )

    report = _make_report(
        hypotheses=[
            _make_hypothesis(supporting_evidence=[evidence]),
            second_hypothesis,
        ]
    )

    registry, compact_evidence = _build_evidence_registry(report)

    assert len(registry) == 1
    assert len(compact_evidence) == 1


def test_resolve_candidate_rejects_unknown_evidence_id():
    candidate = _make_candidate(evidence_ids=["E999"])

    with pytest.raises(ValueError, match="unknown evidence IDs"):
        _resolve_candidate(
            candidate,
            {"E1": _make_evidence()},
            RCAConclusion.LIKELY,
        )


def test_resolve_candidate_rejects_duplicate_evidence_ids():
    candidate = _make_candidate(evidence_ids=["E1", "E1"])

    with pytest.raises(ValueError, match="duplicate evidence IDs"):
        _resolve_candidate(
            candidate,
            {"E1": _make_evidence()},
            RCAConclusion.LIKELY,
        )


def test_resolve_candidate_rejects_corrective_action_without_evidence():
    candidate = _make_candidate(evidence_ids=[])

    with pytest.raises(
        ValueError,
        match="requires supporting RCA evidence",
    ):
        _resolve_candidate(
            candidate,
            {},
            RCAConclusion.LIKELY,
        )


def test_insufficient_evidence_returns_diagnostic_recommendations():
    report = _make_report(
        conclusion=RCAConclusion.INSUFFICIENT_EVIDENCE,
    )

    with patch(
        "incident_copilot.remediation.recommendation_agent.get_groq_llm"
    ) as get_llm:
        recommendations, limitations = generate_recommendation_candidates(
            report
        )

    get_llm.assert_not_called()

    assert len(recommendations) == 2
    assert all(
        item["category"].value == "diagnostic"
        for item in recommendations
    )
    assert all(
        item["supporting_evidence"] == []
        for item in recommendations
    )
    assert any("insufficient" in item.lower() for item in limitations)


def test_no_supporting_evidence_skips_llm():
    report = _make_report(
        hypotheses=[
            _make_hypothesis(
                contradicting_evidence=[_make_evidence()]
            )
        ]
    )

    with patch(
        "incident_copilot.remediation.recommendation_agent.get_groq_llm"
    ) as get_llm:
        recommendations, limitations = generate_recommendation_candidates(
            report
        )

    get_llm.assert_not_called()

    assert len(recommendations) == 2
    assert all(
        item["category"].value == "diagnostic"
        for item in recommendations
    )
    assert any(
        "no supporting rca evidence" in item.lower()
        for item in limitations
    )


def test_valid_llm_recommendation_is_resolved():
    evidence = _make_evidence()
    report = _make_report(
        hypotheses=[
            _make_hypothesis(supporting_evidence=[evidence])
        ]
    )

    output = CandidateRecommendationOutput(
        recommendations=[
            _make_candidate(evidence_ids=["E1"])
        ]
    )

    mock_llm = _mock_llm_output(output)

    with patch(
        "incident_copilot.remediation.recommendation_agent.get_groq_llm",
        return_value=mock_llm,
    ):
        recommendations, limitations = generate_recommendation_candidates(
            report
        )

    assert len(recommendations) == 1
    assert recommendations[0]["action_type"] == (
        RemediationActionType.INCREASE_CAPACITY
    )
    assert recommendations[0]["supporting_evidence"] == [evidence]
    assert recommendations[0]["category"].value == "corrective"
    assert not any("rejected" in item.lower() for item in limitations)


def test_llm_candidate_with_invalid_evidence_is_rejected():
    evidence = _make_evidence()
    report = _make_report(
        hypotheses=[
            _make_hypothesis(supporting_evidence=[evidence])
        ]
    )

    output = CandidateRecommendationOutput(
        recommendations=[
            _make_candidate(evidence_ids=["E999"])
        ]
    )

    mock_llm = _mock_llm_output(output)

    with patch(
        "incident_copilot.remediation.recommendation_agent.get_groq_llm",
        return_value=mock_llm,
    ):
        recommendations, limitations = generate_recommendation_candidates(
            report
        )

    assert recommendations == []
    assert any("unknown evidence IDs" in item for item in limitations)


def test_inconclusive_report_is_passed_to_llm_with_its_conclusion():
    evidence = _make_evidence()
    report = _make_report(
        conclusion=RCAConclusion.INCONCLUSIVE,
        hypotheses=[
            _make_hypothesis(supporting_evidence=[evidence])
        ],
    )

    output = CandidateRecommendationOutput(recommendations=[])
    mock_llm = _mock_llm_output(output)

    with patch(
        "incident_copilot.remediation.recommendation_agent.get_groq_llm",
        return_value=mock_llm,
    ):
        recommendations, _ = generate_recommendation_candidates(report)

    assert recommendations == []

    structured_llm = mock_llm.with_structured_output.return_value
    messages = structured_llm.invoke.call_args.args[0]

    assert '"rca_conclusion":"inconclusive"' in messages[1][1]


def test_invalid_report_type_raises_type_error():
    with pytest.raises(TypeError, match="report must be an RCAReport"):
        generate_recommendation_candidates({"incident_id": "invalid"})


def test_invalid_incident_context_type_raises_type_error():
    report = _make_report()

    with pytest.raises(
        TypeError,
        match="incident_context must be a dictionary",
    ):
        generate_recommendation_candidates(
            report,
            incident_context="invalid",
        )
