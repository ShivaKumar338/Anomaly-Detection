
import pytest

from incident_copilot.rca import reasoning
from incident_copilot.rca.schemas import (
    EvidenceReference,
    RCAConclusion,
)


class FakeStructuredLLM:
    def __init__(self, response):
        self.response = response
        self.messages = None

    def with_structured_output(self, schema, method=None):
        assert schema is reasoning.ReasoningLLMOutput
        assert method == "function_calling"
        return self

    def invoke(self, messages):
        assert len(messages) == 2
        self.messages = messages
        return self.response


def make_valid_response(supporting_evidence_ids=None):
    hypothesis = reasoning.ReasoningLLMHypothesis(
        hypothesis_id="hypothesis-1",
        title="Infrastructure resource pressure",
        explanation="Telemetry indicates elevated resource usage.",
        supporting_evidence_ids=(
            supporting_evidence_ids
            if supporting_evidence_ids is not None
            else ["E1"]
        ),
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


def make_knowledge_context():
    return [
        {
            "chunk_id": "knowledge-123",
            "title": "High CPU utilization troubleshooting",
            "source_name": "cpu_runbook.md",
            "source_type": "synthetic",
            "content": (
                "High CPU utilization can result from increased workload, "
                "resource contention, or inefficient processing."
            ),
            "relevance_reason": "Describes possible CPU pressure mechanisms.",
        }
    ]


def make_correlation_result(evidence=None):
    evidence = evidence or make_evidence()

    return {
        "observation_count": 1,
        "observations": [evidence.model_dump(mode="json")],
        "causality_established": False,
    }


def test_reason_about_evidence_returns_structured_output(monkeypatch):
    expected = make_valid_response()
    evidence = make_evidence()

    monkeypatch.setattr(
        reasoning,
        "get_groq_llm",
        lambda: FakeStructuredLLM(expected),
    )

    result = reasoning.reason_about_evidence(
        correlation_result=make_correlation_result(evidence),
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


def test_knowledge_context_is_separate_from_authoritative_observations(
    monkeypatch,
):
    expected = make_valid_response()
    fake_llm = FakeStructuredLLM(expected)
    evidence = make_evidence()

    monkeypatch.setattr(
        reasoning,
        "get_groq_llm",
        lambda: fake_llm,
    )

    knowledge = make_knowledge_context()

    result = reasoning.reason_about_evidence(
        correlation_result=make_correlation_result(evidence),
        baseline_hypotheses=[],
        knowledge_context=knowledge,
    )

    human_message = fake_llm.messages[1][1]

    # Verify knowledge content is included in the reasoning prompt.
    assert "High CPU utilization troubleshooting" in human_message
    assert (
        "High CPU utilization can result from increased workload"
        in human_message
    )

    # Knowledge chunk IDs must not become authoritative evidence references.
    resolved = result.hypotheses[0]
    assert resolved.supporting_evidence == [evidence]
    assert resolved.supporting_evidence[0].source == "telemetry_records"


def test_knowledge_chunk_id_cannot_be_used_as_evidence_id(monkeypatch):
    # The LLM attempts to cite a knowledge chunk as incident evidence.
    expected = make_valid_response(
        supporting_evidence_ids=["knowledge-123"]
    )

    monkeypatch.setattr(
        reasoning,
        "get_groq_llm",
        lambda: FakeStructuredLLM(expected),
    )

    with pytest.raises(ValueError, match="unknown evidence IDs"):
        reasoning.reason_about_evidence(
            correlation_result=make_correlation_result(),
            baseline_hypotheses=[],
            knowledge_context=make_knowledge_context(),
        )


def test_knowledge_context_does_not_change_evidence_registry(monkeypatch):
    expected = make_valid_response()
    evidence = make_evidence()

    monkeypatch.setattr(
        reasoning,
        "get_groq_llm",
        lambda: FakeStructuredLLM(expected),
    )

    without_knowledge = reasoning.reason_about_evidence(
        correlation_result=make_correlation_result(evidence),
        baseline_hypotheses=[],
    )

    with_knowledge = reasoning.reason_about_evidence(
        correlation_result=make_correlation_result(evidence),
        baseline_hypotheses=[],
        knowledge_context=make_knowledge_context(),
    )

    first = without_knowledge.hypotheses[0]
    second = with_knowledge.hypotheses[0]

    assert first.supporting_evidence == second.supporting_evidence
    assert first.supporting_evidence[0] == evidence
    assert second.supporting_evidence[0] == evidence


def test_knowledge_context_is_optional(monkeypatch):
    expected = make_valid_response()

    monkeypatch.setattr(
        reasoning,
        "get_groq_llm",
        lambda: FakeStructuredLLM(expected),
    )

    result = reasoning.reason_about_evidence(
        correlation_result=make_correlation_result(),
        baseline_hypotheses=[],
        knowledge_context=None,
    )

    assert isinstance(result, reasoning.RCAReasoningOutput)


def test_knowledge_context_rejects_invalid_type(monkeypatch):
    with pytest.raises(TypeError, match="knowledge_context"):
        reasoning.reason_about_evidence(
            correlation_result=make_correlation_result(),
            baseline_hypotheses=[],
            knowledge_context={},
        )


def test_knowledge_context_skips_invalid_chunks(monkeypatch):
    expected = make_valid_response()
    fake_llm = FakeStructuredLLM(expected)

    monkeypatch.setattr(
        reasoning,
        "get_groq_llm",
        lambda: fake_llm,
    )

    result = reasoning.reason_about_evidence(
        correlation_result=make_correlation_result(),
        baseline_hypotheses=[],
        knowledge_context=[
            None,
            {"title": "Missing content"},
            {
                "title": "Valid chunk",
                "content": "CPU pressure can increase during heavy workloads.",
            },
        ],
    )

    human_message = fake_llm.messages[1][1]

    assert "Valid chunk" in human_message
    assert "Missing content" not in human_message
    assert isinstance(result, reasoning.RCAReasoningOutput)


def test_compact_knowledge_context_enforces_content_limits():
    long_content = "A" * 2000

    result = reasoning._compact_knowledge_context(
        [
            {
                "title": "T" * 200,
                "source_name": "S" * 200,
                "source_type": "synthetic",
                "content": long_content,
                "relevance_reason": "R" * 400,
            }
        ]
    )

    assert len(result) == 1
    assert len(result[0]["title"]) == 150
    assert len(result[0]["source_name"]) == 150
    assert len(result[0]["source_type"]) <= 30
    assert len(result[0]["content"]) == 1200
    assert len(result[0]["relevance_reason"]) == 300


def test_compact_knowledge_context_limits_number_of_chunks():
    knowledge = [
        {
            "title": f"Chunk {index}",
            "content": f"Knowledge content {index}",
        }
        for index in range(8)
    ]

    result = reasoning._compact_knowledge_context(knowledge)

    assert len(result) == 5
    assert result[0]["title"] == "Chunk 0"
    assert result[-1]["title"] == "Chunk 4"
