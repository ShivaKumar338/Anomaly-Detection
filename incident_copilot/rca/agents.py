
from typing import Any

from incident_copilot.rca.evidence_correlator import correlate_evidence
from incident_copilot.rca.hypothesis_generator import generate_hypotheses
from incident_copilot.rca.reasoning import reason_about_evidence
from incident_copilot.rca.schemas import (
    RCAConclusion,
    RCAReport,
)
from incident_copilot.rca.state import RCAState
from incident_copilot.rca.validator import validate_rca_output


def evidence_correlation_agent(state: RCAState) -> dict[str, Any]:
    """Correlate evidence already collected by Phase 2."""
    try:
        result = correlate_evidence(
            collected_evidence=state.get("collected_evidence", []),
            telemetry_records=state.get("telemetry_records", []),
            telemetry_thresholds=state.get("telemetry_thresholds", {}),
            log_records=state.get("log_records", []),
        )

        limitations = list(dict.fromkeys([
            *state.get("limitations", []),
            *result.get("limitations", []),
        ]))

        return {
            "correlation_result": result,
            "limitations": limitations,
            "rca_status": "in_progress",
        }

    except Exception as exc:
        return {
            "rca_status": "failed",
            "errors": [
                *state.get("errors", []),
                f"Evidence correlation failed: {exc}",
            ],
        }


def hypothesis_generation_agent(state: RCAState) -> dict[str, Any]:
    """Generate deterministic baseline root-cause hypotheses."""
    try:
        correlation_result = state.get("correlation_result")
        if not isinstance(correlation_result, dict):
            raise ValueError("Correlation result is unavailable.")

        result = generate_hypotheses(
            correlation_result=correlation_result,
            incident_context=state.get("incident_context", {}),
        )

        return {
            "hypotheses": result["hypotheses"],
            "limitations": list(dict.fromkeys([
                *state.get("limitations", []),
                *result.get("limitations", []),
            ])),
        }

    except Exception as exc:
        return {
            "rca_status": "failed",
            "errors": [
                *state.get("errors", []),
                f"Hypothesis generation failed: {exc}",
            ],
        }


def reasoning_agent(state: RCAState) -> dict[str, Any]:
    """Evaluate baseline hypotheses using the configured Groq model."""
    try:
        correlation_result = state.get("correlation_result")
        if not isinstance(correlation_result, dict):
            raise ValueError("Correlation result is unavailable.")

        baseline_hypotheses = [
            hypothesis.model_dump(mode="json")
            for hypothesis in state.get("hypotheses", [])
        ]

        result = reason_about_evidence(
            correlation_result=correlation_result,
            baseline_hypotheses=baseline_hypotheses,
            incident_context=state.get("incident_context", {}),
        )

        return {
            "reasoning_result": result,
            "limitations": list(dict.fromkeys([
                *state.get("limitations", []),
                *result.limitations,
            ])),
        }

    except Exception as exc:
        return {
            "rca_status": "failed",
            "errors": [
                *state.get("errors", []),
                f"LLM reasoning failed: {exc}",
            ],
        }


def evidence_validation_agent(state: RCAState) -> dict[str, Any]:
    """Validate LLM reasoning against authoritative observations."""
    try:
        reasoning_result = state.get("reasoning_result")
        correlation_result = state.get("correlation_result")

        if reasoning_result is None:
            raise ValueError("LLM reasoning result is unavailable.")

        if not isinstance(correlation_result, dict):
            raise ValueError("Correlation result is unavailable.")

        validated = validate_rca_output(
            rca_output=reasoning_result,
            correlation_result=correlation_result,
        )

        return {
            "validated_reasoning": validated,
            "hypotheses": validated.hypotheses,
            "conclusion": validated.conclusion,
            "summary": validated.summary,
            "limitations": list(dict.fromkeys([
                *state.get("limitations", []),
                *validated.limitations,
            ])),
        }

    except Exception as exc:
        return {
            "rca_status": "failed",
            "errors": [
                *state.get("errors", []),
                f"Evidence validation failed: {exc}",
            ],
        }


def rca_finalizer_agent(state: RCAState) -> dict[str, Any]:
    """Build the final RCA report from validated reasoning."""
    if state.get("rca_status") == "failed":
        return {"rca_status": "failed"}

    try:
        conclusion = state.get("conclusion")
        hypotheses = state.get("hypotheses", [])

        if conclusion is None or not hypotheses:
            raise ValueError(
                "Validated conclusion or hypotheses are unavailable."
            )

        selected_hypothesis_id = None

        if conclusion == RCAConclusion.LIKELY:
            selected = max(
                hypotheses,
                key=lambda item: item.confidence_estimate,
            )
            selected_hypothesis_id = selected.hypothesis_id

        report = RCAReport(
            incident_id=state["incident_id"],
            conclusion=conclusion,
            summary=state.get("summary") or (
                "Root cause analysis completed."
            ),
            hypotheses=hypotheses,
            selected_hypothesis_id=selected_hypothesis_id,
            limitations=list(dict.fromkeys(
                state.get("limitations", [])
            )),
        )

        status = (
            "completed"
            if conclusion == RCAConclusion.LIKELY
            else "inconclusive"
        )

        return {
            "rca_report": report,
            "selected_hypothesis_id": selected_hypothesis_id,
            "rca_status": status,
        }

    except Exception as exc:
        return {
            "rca_status": "failed",
            "errors": [
                *state.get("errors", []),
                f"RCA finalization failed: {exc}",
            ],
        }
