
import pytest

from incident_copilot.rca.hypothesis_generator import (
    generate_hypotheses,
)


@pytest.fixture
def correlation_result():
    return {
        "observation_count": 3,
        "observations": [
            {
                "source": "anomaly_detection_model",
                "evidence_path": "collected_evidence[0].evidence[0]",
                "observation": "Anomaly detection recorded MSE 0.85 against threshold 0.5; threshold exceeded: True.",
                "observed_at": "2026-12-26T10:00:00+00:00",
            },
            {
                "source": "telemetry_records",
                "evidence_path": "telemetry_records[0].cpu_r",
                "observation": "Telemetry feature 'cpu_r' recorded value 0.95, exceeding its configured threshold 0.8.",
                "observed_at": "2026-12-26T10:00:30+00:00",
            },
            {
                "source": "system_logs",
                "evidence_path": "log_records[0]",
                "observation": "ERROR log: Service connection timeout",
                "observed_at": "2026-12-26T10:00:45+00:00",
            },
        ],
        "correlation_window_seconds": 60,
        "correlation_count": 2,
        "correlations": [
            {
                "relationship": "temporal_proximity_only",
            },
            {
                "relationship": "temporal_proximity_only",
            },
        ],
        "limitations": [],
        "causality_established": False,
    }


def test_generates_competing_hypotheses(correlation_result):
    result = generate_hypotheses(correlation_result)

    assert result["hypothesis_count"] == 3

    titles = {
        hypothesis.title
        for hypothesis in result["hypotheses"]
    }

    assert "Infrastructure resource or performance degradation" in titles
    assert "Application or service-level failure" in titles
    assert "Abnormal system behavior detected" in titles


def test_hypotheses_contain_valid_supporting_evidence(
    correlation_result,
):
    result = generate_hypotheses(correlation_result)

    for hypothesis in result["hypotheses"]:
        for evidence in hypothesis.supporting_evidence:
            assert evidence.evidence_path
            assert evidence.observation
            assert evidence.source in {
                "anomaly_detection_model",
                "telemetry_records",
                "system_logs",
                "incident_context",
            }


def test_hypotheses_preserve_exact_evidence_paths(
    correlation_result,
):
    result = generate_hypotheses(correlation_result)

    all_paths = {
        evidence.evidence_path
        for hypothesis in result["hypotheses"]
        for evidence in hypothesis.supporting_evidence
    }

    assert "collected_evidence[0].evidence[0]" in all_paths
    assert "telemetry_records[0].cpu_r" in all_paths
    assert "log_records[0]" in all_paths


def test_hypotheses_do_not_claim_causality(correlation_result):
    result = generate_hypotheses(correlation_result)

    assert result["causality_established"] is False

    assert any(
        "not proof" in limitation
        for limitation in result["limitations"]
    )


def test_confidence_estimates_are_valid(correlation_result):
    result = generate_hypotheses(correlation_result)

    for hypothesis in result["hypotheses"]:
        assert 0.0 <= hypothesis.confidence_estimate <= 1.0

        assert hypothesis.confidence_level in {
            "low",
            "medium",
            "high",
        }


def test_hypotheses_include_missing_evidence(correlation_result):
    result = generate_hypotheses(correlation_result)

    for hypothesis in result["hypotheses"]:
        assert len(hypothesis.missing_evidence) > 0


def test_handles_empty_observations():
    result = generate_hypotheses(
        {
            "observations": [],
            "correlations": [],
            "limitations": [],
            "causality_established": False,
        }
    )

    assert result["hypothesis_count"] == 1

    hypothesis = result["hypotheses"][0]

    assert hypothesis.confidence_level == "low"
    assert hypothesis.supporting_evidence == []
    assert hypothesis.missing_evidence


def test_skips_invalid_observations():
    result = generate_hypotheses(
        {
            "observations": [
                {"invalid": "observation"},
            ],
            "correlations": [],
            "limitations": [],
            "causality_established": False,
        }
    )

    assert result["hypothesis_count"] == 1

    assert any(
        "could not be validated" in limitation
        for limitation in result["limitations"]
    )


def test_preserves_correlation_limitations(correlation_result):
    correlation_result["limitations"] = [
        "Telemetry timestamp missing."
    ]

    result = generate_hypotheses(correlation_result)

    assert "Telemetry timestamp missing." in result["limitations"]


def test_does_not_mutate_correlation_result(correlation_result):
    original_observations = [
        observation.copy()
        for observation in correlation_result["observations"]
    ]

    generate_hypotheses(correlation_result)

    assert correlation_result["observations"] == original_observations
