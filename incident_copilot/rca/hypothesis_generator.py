
from typing import Any

from incident_copilot.rca.schemas import (
    EvidenceReference,
    RootCauseHypothesis,
)


def _to_evidence_reference(
    observation: dict[str, Any],
) -> EvidenceReference | None:
    """Convert a serialized observation into a validated reference."""

    try:
        return EvidenceReference.model_validate(observation)
    except Exception:
        return None


def _confidence_level(confidence: float) -> str:
    """Map a conservative reasoning estimate to a confidence label."""

    if confidence >= 0.75:
        return "high"

    if confidence >= 0.45:
        return "medium"

    return "low"


def _create_hypothesis(
    title: str,
    explanation: str,
    supporting: list[EvidenceReference],
    missing_evidence: list[str],
    confidence: float,
    contradicting: list[EvidenceReference] | None = None,
) -> RootCauseHypothesis:
    """Create a validated root-cause hypothesis."""

    confidence = max(0.0, min(1.0, confidence))

    return RootCauseHypothesis(
        title=title,
        explanation=explanation,
        supporting_evidence=supporting,
        contradicting_evidence=contradicting or [],
        missing_evidence=missing_evidence,
        confidence_estimate=confidence,
        confidence_level=_confidence_level(confidence),
    )


def generate_hypotheses(
    correlation_result: dict[str, Any],
    incident_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Generate deterministic candidate root causes from collected evidence.

    This is a rule-based baseline. It does not establish causality.
    LLM-based reasoning will be added separately.
    """

    incident_context = incident_context or {}

    raw_observations = correlation_result.get("observations", [])

    observations: list[EvidenceReference] = []
    limitations: list[str] = list(
        correlation_result.get("limitations", [])
    )

    for index, observation in enumerate(raw_observations):
        if not isinstance(observation, dict):
            limitations.append(
                f"Observation {index} has an invalid structure."
            )
            continue

        reference = _to_evidence_reference(observation)

        if reference is None:
            limitations.append(
                f"Observation {index} could not be validated."
            )
            continue

        observations.append(reference)

    anomaly_evidence = [
        item for item in observations
        if item.source == "anomaly_detection_model"
    ]

    telemetry_evidence = [
        item for item in observations
        if item.source == "telemetry_records"
    ]

    log_evidence = [
        item for item in observations
        if item.source == "system_logs"
    ]

    hypotheses: list[RootCauseHypothesis] = []

    # ---------------------------------------------------------
    # 1. Telemetry-related hypothesis.
    # ---------------------------------------------------------

    if telemetry_evidence:
        hypotheses.append(
            _create_hypothesis(
                title="Infrastructure resource or performance degradation",
                explanation=(
                    "One or more infrastructure telemetry features "
                    "exceeded their configured thresholds. This may "
                    "indicate resource pressure or performance "
                    "degradation, but the available observations "
                    "do not independently establish the underlying cause."
                ),
                supporting=telemetry_evidence,
                missing_evidence=[
                    "Historical telemetry baseline.",
                    "Resource utilization trends before the incident.",
                    "Service and infrastructure dependency information.",
                    "Independent confirmation of resource saturation.",
                ],
                confidence=0.50,
            )
        )

    # ---------------------------------------------------------
    # 2. Application or service error hypothesis.
    # ---------------------------------------------------------

    if log_evidence:
        hypotheses.append(
            _create_hypothesis(
                title="Application or service-level failure",
                explanation=(
                    "Warning, error, or critical log observations "
                    "were collected during the investigation. These "
                    "may indicate an application or service-level "
                    "failure, but the log messages alone do not "
                    "establish the initiating cause."
                ),
                supporting=log_evidence,
                missing_evidence=[
                    "Application stack traces and exception details.",
                    "Service dependency health.",
                    "Request and distributed trace information.",
                    "Recent deployment or configuration changes.",
                ],
                confidence=0.50,
            )
        )

    # ---------------------------------------------------------
    # 3. Anomaly detection hypothesis.
    # ---------------------------------------------------------

    if anomaly_evidence:
        hypotheses.append(
            _create_hypothesis(
                title="Abnormal system behavior detected",
                explanation=(
                    "The anomaly detection model recorded observations "
                    "where reconstruction error exceeded its configured "
                    "threshold. This confirms detected abnormal behavior, "
                    "but does not identify the underlying root cause."
                ),
                supporting=anomaly_evidence,
                missing_evidence=[
                    "Additional infrastructure telemetry.",
                    "Relevant application and system logs.",
                    "Historical normal operating behavior.",
                    "Independent confirmation of the suspected failure.",
                ],
                confidence=0.40,
            )
        )

    # ---------------------------------------------------------
    # 4. Insufficient evidence.
    # ---------------------------------------------------------

    if not hypotheses:
        hypotheses.append(
            _create_hypothesis(
                title="Root cause cannot currently be determined",
                explanation=(
                    "The investigation did not provide enough valid "
                    "observations to generate a meaningful root-cause "
                    "candidate."
                ),
                supporting=[],
                missing_evidence=[
                    "Valid anomaly detection evidence.",
                    "Infrastructure telemetry observations.",
                    "Relevant application or system logs.",
                ],
                confidence=0.10,
            )
        )

        limitations.append(
            "Insufficient valid observations for root-cause analysis."
        )

    # ---------------------------------------------------------
    # 5. Temporal relationship limitations.
    # ---------------------------------------------------------

    correlations = correlation_result.get("correlations", [])

    if correlations:
        limitations.append(
            "Temporal proximity between observations is not proof "
            "of a causal relationship."
        )

    if correlation_result.get("causality_established") is not False:
        limitations.append(
            "The correlation result did not explicitly confirm "
            "that causality remains unestablished."
        )

    if incident_context:
        limitations.append(
            "Incident context was supplied but has not yet been "
            "used to establish or rank root causes."
        )

    return {
        "hypotheses": hypotheses,
        "hypothesis_count": len(hypotheses),
        "limitations": list(dict.fromkeys(limitations)),
        "causality_established": False,
    }
