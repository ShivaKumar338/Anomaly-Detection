
from typing import Any

from pydantic import ValidationError

from incident_copilot.rca.reasoning import RCAReasoningOutput
from incident_copilot.rca.schemas import (
    EvidenceReference,
    RCAConclusion,
)


def _evidence_key(reference: EvidenceReference) -> tuple:
    """Create an exact identity key for an evidence reference."""

    return (
        reference.source,
        reference.evidence_path,
        reference.observation,
        reference.observed_at,
    )


def _parse_reference(
    observation: dict[str, Any],
) -> EvidenceReference | None:
    """Parse and validate a serialized evidence observation."""

    try:
        return EvidenceReference.model_validate(observation)
    except ValidationError:
        return None


def validate_rca_output(
    rca_output: RCAReasoningOutput,
    correlation_result: dict[str, Any],
) -> RCAReasoningOutput:
    """
    Validate LLM-generated RCA evidence against collected observations.

    Reject fabricated or modified evidence references.

    Conservatively downgrade LIKELY conclusions while the evidence
    pipeline explicitly reports that causality has not been established.
    """

    if not isinstance(rca_output, RCAReasoningOutput):
        raise TypeError("rca_output must be an RCAReasoningOutput.")

    if not isinstance(correlation_result, dict):
        raise TypeError("correlation_result must be a dictionary.")

    raw_observations = correlation_result.get("observations", [])

    if not isinstance(raw_observations, list):
        raise TypeError("Collected observations must be a list.")

    # Build the authoritative evidence reference set.
    valid_evidence = set()

    for index, observation in enumerate(raw_observations):
        if not isinstance(observation, dict):
            raise TypeError(
                f"Collected observation {index} has an invalid structure."
            )

        reference = _parse_reference(observation)

        if reference is None:
            raise ValueError(
                f"Collected observation {index} is not a valid "
                "EvidenceReference."
            )

        valid_evidence.add(_evidence_key(reference))

    # Validate every LLM-generated evidence reference.
    for hypothesis in rca_output.hypotheses:
        all_references = (
            hypothesis.supporting_evidence
            + hypothesis.contradicting_evidence
        )

        for reference in all_references:
            if _evidence_key(reference) not in valid_evidence:
                raise ValueError(
                    "RCA hypothesis contains an evidence reference "
                    "that does not match collected evidence: "
                    f"{reference.evidence_path}"
                )

    # Validate conclusion conservatively.
    limitations = list(rca_output.limitations)
    conclusion = rca_output.conclusion

    causality_established = (
        correlation_result.get("causality_established") is True
    )

    if (
        conclusion == RCAConclusion.LIKELY
        and not causality_established
    ):
        conclusion = RCAConclusion.INCONCLUSIVE

        limitations.append(
            "The LLM proposed a likely root cause, but the collected "
            "evidence has not established causality. The conclusion "
            "was downgraded to inconclusive."
        )

    # Return a new validated object without mutating the original.
    return rca_output.model_copy(
        update={
            "conclusion": conclusion,
            "limitations": list(dict.fromkeys(limitations)),
        }
    )
