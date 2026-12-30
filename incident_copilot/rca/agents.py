
from typing import Any

from incident_copilot.knowledge.self_rag import SelfRAGService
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

    # Agent boundary: convert unexpected failures into workflow state.
    except Exception as exc:  # noqa: BLE001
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
            raise TypeError("Correlation result is unavailable.")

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

    # Agent boundary: preserve failure details for the RCA workflow.
    except Exception as exc:  # noqa: BLE001
        return {
            "rca_status": "failed",
            "errors": [
                *state.get("errors", []),
                f"Hypothesis generation failed: {exc}",
            ],
        }


def knowledge_retrieval_agent(state: RCAState) -> dict[str, Any]:
    """
    Retrieve relevant operational knowledge using Self-RAG.

    Retrieved knowledge is contextual information only.
    It must never become authoritative incident evidence.
    Retrieval failures do not stop the RCA workflow.
    """
    try:
        incident_context = state.get("incident_context", {})
        correlation_result = state.get("correlation_result", {})
        hypotheses = state.get("hypotheses", [])

        if not isinstance(incident_context, dict):
            raise TypeError("Incident context must be a dictionary.")

        if not isinstance(correlation_result, dict):
            raise TypeError("Correlation result must be a dictionary.")

        if not isinstance(hypotheses, list):
            raise TypeError("Hypotheses must be a list.")

        query_parts: list[str] = []

        # Incident description.
        description = incident_context.get("description")
        if isinstance(description, str) and description.strip():
            query_parts.append(description.strip())

        # Relevant incident metadata.
        for key in (
            "service_name",
            "service",
            "severity",
            "incident_type",
        ):
            value = incident_context.get(key)

            if isinstance(value, str) and value.strip():
                query_parts.append(f"{key}: {value.strip()}")

        # Baseline hypothesis titles.
        for hypothesis in hypotheses[:3]:
            if isinstance(hypothesis, dict):
                title = hypothesis.get("title")
            else:
                title = getattr(hypothesis, "title", None)

            if isinstance(title, str) and title.strip():
                query_parts.append(f"Hypothesis: {title.strip()}")

        # Correlated observations.
        observations = correlation_result.get("observations", [])

        if isinstance(observations, list):
            for observation in observations[:3]:
                if isinstance(observation, dict):
                    description = observation.get("description")

                    if isinstance(description, str) and description.strip():
                        query_parts.append(
                            f"Observation: {description.strip()}"
                        )

        query = "\n".join(query_parts).strip()

        if not query:
            return {
                "knowledge_context": [],
                "limitations": list(dict.fromkeys([
                    *state.get("limitations", []),
                    "Knowledge retrieval skipped: no usable incident query.",
                ])),
            }

        service = SelfRAGService(top_k=5)
        result = service.retrieve(query)

        relevant_chunks = result.relevant_chunks

        if not isinstance(relevant_chunks, list):
            relevant_chunks = []

        return {
            "knowledge_context": relevant_chunks,
            "limitations": list(dict.fromkeys([
                *state.get("limitations", []),
                *result.limitations,
            ])),
        }

    # Optional enrichment: retrieval failures must not break RCA.
    except Exception as exc:  # noqa: BLE001
        return {
            "knowledge_context": [],
            "limitations": list(dict.fromkeys([
                *state.get("limitations", []),
                f"Knowledge retrieval unavailable: {exc}",
            ])),
        }


def reasoning_agent(state: RCAState) -> dict[str, Any]:
    """Evaluate baseline hypotheses using Groq and optional knowledge context."""
    try:
        correlation_result = state.get("correlation_result")

        if not isinstance(correlation_result, dict):
            raise TypeError("Correlation result is unavailable.")

        baseline_hypotheses = [
            hypothesis.model_dump(mode="json")
            for hypothesis in state.get("hypotheses", [])
        ]

        knowledge_context = state.get("knowledge_context", [])

        if not isinstance(knowledge_context, list):
            knowledge_context = []

        result = reason_about_evidence(
            correlation_result=correlation_result,
            baseline_hypotheses=baseline_hypotheses,
            incident_context=state.get("incident_context", {}),
            knowledge_context=knowledge_context,
        )

        return {
            "reasoning_result": result,
            "limitations": list(dict.fromkeys([
                *state.get("limitations", []),
                *result.limitations,
            ])),
        }

    # Agent boundary: convert LLM and reasoning failures into workflow state.
    except Exception as exc:  # noqa: BLE001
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
            raise TypeError("Correlation result is unavailable.")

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

    # Agent boundary: validation failures must be recorded in RCA state.
    except Exception as exc:  # noqa: BLE001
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

    # Finalization boundary: return a structured failure instead of crashing.
    except Exception as exc:  # noqa: BLE001
        return {
            "rca_status": "failed",
            "errors": [
                *state.get("errors", []),
                f"RCA finalization failed: {exc}",
            ],
        }
