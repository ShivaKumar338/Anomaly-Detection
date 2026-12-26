
import pytest

from incident_copilot.rca.reasoning import RCAReasoningOutput
from incident_copilot.rca.schemas import (
    EvidenceReference,
    RCAConclusion,
    RootCauseHypothesis,
)
from incident_copilot.rca.validator import validate_rca_output


def make_evidence():
    return EvidenceReference(
        source="telemetry_records",
        evidence_path="telemetry_records[0].cpu_r",
        observation=(
            "Telemetry feature 'cpu_r' recorded value 0.9, "
            "exceeding its configured threshold 0.8."
        ),
        observed_at=None,
    )


def make_output(evidence=None, conclusion=RCAConclusion.INCONCLUSIVE):
    hypothesis = RootCauseHypothesis(
        title="Infrastructure resource pressure",
        explanation="A telemetry threshold was exceeded.",
        supporting_evidence=[evidence] if evidence else [],
        confidence_estimate=0.6,
        confidence_level="medium",
    )

    return RCAReasoningOutput(
        conclusion=conclusion,
        summary="Incident evidence was analyzed.",
        hypotheses=[hypothesis],
        limitations=[],
    )


def make_correlation_result(evidence=None, causality=False):
    observations = [evidence.model_dump(mode="json")] if evidence else []

    return {
        "observations": observations,
        "causality_established": causality,
    }


def test_valid_evidence_reference_is_accepted():
    evidence = make_evidence()
    output = make_output(evidence)

    result = validate_rca_output(
        output,
        make_correlation_result(evidence),
    )

    assert result.conclusion == RCAConclusion.INCONCLUSIVE
    assert len(result.hypotheses[0].supporting_evidence) == 1


def test_fabricated_evidence_reference_is_rejected():
    fabricated = make_evidence().model_copy(
        update={"evidence_path": "telemetry_records[99].cpu_r"}
    )

    output = make_output(fabricated)
    actual = make_evidence()

    with pytest.raises(ValueError, match="does not match collected evidence"):
        validate_rca_output(
            output,
            make_correlation_result(actual),
        )


def test_modified_observation_is_rejected():
    fabricated = make_evidence().model_copy(
        update={"observation": "CPU usage reached 100%."}
    )

    output = make_output(fabricated)
    actual = make_evidence()

    with pytest.raises(ValueError, match="does not match collected evidence"):
        validate_rca_output(
            output,
            make_correlation_result(actual),
        )


def test_likely_conclusion_is_downgraded_without_causality():
    evidence = make_evidence()

    output = make_output(
        evidence,
        conclusion=RCAConclusion.LIKELY,
    )

    result = validate_rca_output(
        output,
        make_correlation_result(evidence, causality=False),
    )

    assert result.conclusion == RCAConclusion.INCONCLUSIVE
    assert any(
        "causality" in limitation.lower()
        for limitation in result.limitations
    )


def test_likely_conclusion_preserved_when_causality_is_established():
    evidence = make_evidence()

    output = make_output(
        evidence,
        conclusion=RCAConclusion.LIKELY,
    )

    result = validate_rca_output(
        output,
        make_correlation_result(evidence, causality=True),
    )

    assert result.conclusion == RCAConclusion.LIKELY


def test_invalid_correlation_observations_are_rejected():
    output = make_output()

    with pytest.raises(ValueError, match="invalid structure"):
        validate_rca_output(
            output,
            {"observations": ["invalid"]},
        )


def test_invalid_function_arguments_are_rejected():
    with pytest.raises(TypeError, match="rca_output"):
        validate_rca_output({}, {})

    with pytest.raises(TypeError, match="correlation_result"):
        validate_rca_output(make_output(), [])
