
from types import SimpleNamespace

import pytest

from incident_copilot.rca import agents
from incident_copilot.rca.reasoning import RCAReasoningOutput
from incident_copilot.rca.schemas import (
    RCAConclusion,
    RootCauseHypothesis,
)
from incident_copilot.rca.workflow import create_rca_workflow


def make_initial_state():
    return {
        "incident_id": "test-incident-001",
        "incident_context": {
            "incident_id": "test-incident-001",
            "description": "Test infrastructure incident",
        },
        "collected_evidence": [],
        "telemetry_records": [],
        "telemetry_thresholds": {},
        "log_records": [],
        "log_start_time": None,
        "log_end_time": None,
        "anomaly_evidence_status": "completed",
        "telemetry_evidence_status": "completed",
        "log_evidence_status": "completed",
        "rca_status": "pending",
        "correlation_result": {},
        "knowledge_context": [],
        "reasoning_result": None,
        "validated_reasoning": None,
        "hypotheses": [],
        "selected_hypothesis_id": None,
        "conclusion": None,
        "summary": None,
        "limitations": [],
        "rca_report": None,
        "errors": [],
    }


def make_mock_reasoning_output():
    hypothesis = RootCauseHypothesis(
        title="Insufficient evidence",
        explanation=(
            "The available observations do not establish "
            "a specific root cause."
        ),
        supporting_evidence=[],
        contradicting_evidence=[],
        missing_evidence=[
            "Additional infrastructure telemetry",
            "Relevant system logs",
        ],
        confidence_estimate=0.2,
        confidence_level="low",
    )

    return RCAReasoningOutput(
        conclusion=RCAConclusion.INSUFFICIENT_EVIDENCE,
        summary=(
            "The available evidence is insufficient "
            "to determine the root cause."
        ),
        hypotheses=[hypothesis],
        limitations=["No additional evidence was provided."],
    )


def make_mock_knowledge_result(chunks=None, limitations=None):
    return SimpleNamespace(
        relevant_chunks=chunks or [],
        limitations=limitations or [],
    )


class FakeSelfRAGService:
    """Deterministic Self-RAG replacement for workflow tests."""

    result = make_mock_knowledge_result()

    def __init__(self, *args, **kwargs):
        pass

    def retrieve(self, query):
        return self.result


@pytest.fixture
def mock_self_rag(monkeypatch):
    FakeSelfRAGService.result = make_mock_knowledge_result()

    monkeypatch.setattr(
        agents,
        "SelfRAGService",
        FakeSelfRAGService,
    )

    return FakeSelfRAGService


def test_rca_workflow_completes_with_mocked_reasoning(
    monkeypatch,
    mock_self_rag,
):
    expected = make_mock_reasoning_output()

    def mock_reasoning(**kwargs):
        return expected

    monkeypatch.setattr(
        agents,
        "reason_about_evidence",
        mock_reasoning,
    )

    graph = create_rca_workflow()
    result = graph.invoke(make_initial_state())

    assert result["rca_status"] == "inconclusive"
    assert result["conclusion"] == RCAConclusion.INSUFFICIENT_EVIDENCE
    assert result["rca_report"] is not None
    assert result["rca_report"].incident_id == "test-incident-001"
    assert len(result["hypotheses"]) >= 1
    assert result["selected_hypothesis_id"] is None
    assert result["errors"] == []


def test_rca_workflow_handles_llm_failure(
    monkeypatch,
    mock_self_rag,
):
    def failing_reasoning(**kwargs):
        raise RuntimeError("Simulated Groq API failure")

    monkeypatch.setattr(
        agents,
        "reason_about_evidence",
        failing_reasoning,
    )

    graph = create_rca_workflow()
    result = graph.invoke(make_initial_state())

    assert result["rca_status"] == "failed"
    assert any(
        "LLM reasoning failed" in error
        for error in result["errors"]
    )
    assert result["rca_report"] is None


def test_rca_workflow_handles_correlation_failure(
    monkeypatch,
    mock_self_rag,
):
    def failing_correlation(**kwargs):
        raise RuntimeError("Simulated correlation failure")

    monkeypatch.setattr(
        agents,
        "correlate_evidence",
        failing_correlation,
    )

    graph = create_rca_workflow()
    result = graph.invoke(make_initial_state())

    assert result["rca_status"] == "failed"
    assert any(
        "Evidence correlation failed" in error
        for error in result["errors"]
    )
    assert result["rca_report"] is None


def test_rca_workflow_retrieves_knowledge_before_reasoning(
    monkeypatch,
    mock_self_rag,
):
    knowledge_chunks = [
        {
            "chunk_id": "knowledge-001",
            "title": "CPU troubleshooting",
            "source_name": "Demo Runbook",
            "source_type": "synthetic",
            "content": "High CPU can result from increased workload.",
            "relevance_reason": "Relevant to infrastructure incidents.",
        }
    ]

    mock_self_rag.result = make_mock_knowledge_result(
        chunks=knowledge_chunks,
    )

    captured = {}

    def mock_reasoning(**kwargs):
        captured.update(kwargs)
        return make_mock_reasoning_output()

    monkeypatch.setattr(
        agents,
        "reason_about_evidence",
        mock_reasoning,
    )

    graph = create_rca_workflow()
    result = graph.invoke(make_initial_state())

    assert result["rca_status"] == "inconclusive"
    assert result["knowledge_context"] == knowledge_chunks
    assert captured["knowledge_context"] == knowledge_chunks
    assert "Test infrastructure incident" in captured["incident_context"]["description"]


def test_rca_workflow_continues_when_knowledge_retrieval_fails(
    monkeypatch,
):
    class FailingSelfRAGService:
        def __init__(self, *args, **kwargs):
            pass

        def retrieve(self, query):
            raise RuntimeError("Simulated knowledge retrieval failure")

    monkeypatch.setattr(
        agents,
        "SelfRAGService",
        FailingSelfRAGService,
    )

    expected = make_mock_reasoning_output()
    captured = {}

    def mock_reasoning(**kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(
        agents,
        "reason_about_evidence",
        mock_reasoning,
    )

    graph = create_rca_workflow()
    result = graph.invoke(make_initial_state())

    assert result["rca_status"] == "inconclusive"
    assert result["knowledge_context"] == []
    assert captured["knowledge_context"] == []
    assert any(
        "Knowledge retrieval unavailable" in limitation
        for limitation in result["limitations"]
    )
    assert result["errors"] == []


def test_retrieved_knowledge_does_not_change_authoritative_evidence(
    monkeypatch,
    mock_self_rag,
):
    knowledge_chunks = [
        {
            "chunk_id": "knowledge-123",
            "title": "CPU troubleshooting",
            "source_name": "Demo Runbook",
            "source_type": "synthetic",
            "content": "High CPU can result from increased workload.",
            "relevance_reason": "Related to CPU utilization.",
        }
    ]

    mock_self_rag.result = make_mock_knowledge_result(
        chunks=knowledge_chunks,
    )

    captured = {}

    def mock_reasoning(**kwargs):
        captured.update(kwargs)
        return make_mock_reasoning_output()

    monkeypatch.setattr(
        agents,
        "reason_about_evidence",
        mock_reasoning,
    )

    graph = create_rca_workflow()
    result = graph.invoke(make_initial_state())

    assert result["knowledge_context"] == knowledge_chunks

    # Knowledge is supplied separately from correlation observations.
    assert captured["knowledge_context"] == knowledge_chunks
    assert captured["correlation_result"] == result["correlation_result"]

    # Retrieved chunk IDs must never enter authoritative observations.
    observation_ids = {
        str(observation.get("evidence_id", ""))
        for observation in result["correlation_result"].get(
            "observations", []
        )
        if isinstance(observation, dict)
    }

    assert "knowledge-123" not in observation_ids
