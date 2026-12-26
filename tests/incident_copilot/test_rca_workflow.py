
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


def test_rca_workflow_completes_with_mocked_reasoning(monkeypatch):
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


def test_rca_workflow_handles_llm_failure(monkeypatch):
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


def test_rca_workflow_handles_correlation_failure(monkeypatch):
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
