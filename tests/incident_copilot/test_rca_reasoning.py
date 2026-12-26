
import pytest

from incident_copilot.rca import reasoning
from incident_copilot.rca.schemas import (
    EvidenceReference,
    RCAConclusion,
)


class FakeStructuredLLM:
    def __init__(self, response):
        self.response = response

    def with_structured_output(self, schema, method=None):
        assert schema is reasoning.ReasoningLLMOutput
        assert method == "function_calling"
        return self

    def invoke(self, messages):
        assert len(messages) == 2
        return self.response


def make_valid_response():
    hypothesis = reasoning.ReasoningLLMHypothesis(
        hypothesis_id="hypothesis-1",
        title="Infrastructure resource pressure",
        explanation="Telemetry indicates elevated resource usage.",
        supporting_evidence_ids=["E1"],
        contradicting_evidence_ids=[],
        missing_evidence=["Additional infrastructure logs"],
        confidence_estimate=0.6,
        confidence_level="medium",
    )

    return reasoning.ReasoningLLMOutput(
        conclusion=RCAConclusion.INCONCLUSIVE,
        summary="Telemetry indicates resource pressure, but causality is unconfirmed.",
        hypotheses=[hypothesis],
        limitations=["The evidence does not establish causality."],
    )


def make_evidence():
    return EvidenceReference(
        source="telemetry_records",
        evidence_path="telemetry_records[0].cpu_r",
        observation="CPU utilization exceeded its configured threshold.",
    )


def test_reason_about_evidence_returns_structured_output(monkeypatch):
    expected = make_valid_response()
    evidence = make_evidence()

    monkeypatch.setattr(
        reasoning,
        "get_groq_llm",
        lambda: FakeStructuredLLM(expected),
    )

    result = reasoning.reason_about_evidence(
        correlation_result={
            "observation_count": 1,
            "observations": [evidence.model_dump(mode="json")],
            "causality_established": False,
        },
        baseline_hypotheses=[],
        incident_context={"incident_id": "test-incident"},
    )

    assert isinstance(result, reasoning.RCAReasoningOutput)
    assert result.conclusion == RCAConclusion.INCONCLUSIVE
    assert len(result.hypotheses) == 1

    resolved = result.hypotheses[0]
    assert resolved.hypothesis_id == "hypothesis-1"
    assert resolved.supporting_evidence == [evidence]
    assert resolved.supporting_evidence[0] is not evidence
    assert resolved.supporting_evidence[0] == evidence


def test_reason_about_evidence_rejects_invalid_correlation_result():
    with pytest.raises(TypeError, match="correlation_result"):
        reasoning.reason_about_evidence(
            correlation_result=[],
            baseline_hypotheses=[],
        )


def test_reason_about_evidence_rejects_invalid_baseline_hypotheses():
    with pytest.raises(TypeError, match="baseline_hypotheses"):
        reasoning.reason_about_evidence(
            correlation_result={},
            baseline_hypotheses={},
        )


def test_reasoning_propagates_llm_errors(monkeypatch):
    class FailingLLM:
        def with_structured_output(self, schema, method=None):
            assert schema is reasoning.ReasoningLLMOutput
            return self

        def invoke(self, messages):
            raise RuntimeError("Simulated LLM failure")

    monkeypatch.setattr(
        reasoning,
        "get_groq_llm",
        lambda: FailingLLM(),
    )

    with pytest.raises(RuntimeError, match="Simulated LLM failure"):
        reasoning.reason_about_evidence(
            correlation_result={"observations": []},
            baseline_hypotheses=[],
        )
