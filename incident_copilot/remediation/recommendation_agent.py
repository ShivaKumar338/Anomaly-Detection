
import json
from typing import Any

from incident_copilot.rca.llm import get_groq_llm
from incident_copilot.rca.schemas import (
    EvidenceReference,
    RCAConclusion,
    RCAReport,
)
from incident_copilot.remediation.action_registry import (
    validate_action_for_rca,
)
from incident_copilot.remediation.schemas import (
    CandidateRecommendation,
    CandidateRecommendationOutput,
)


def _build_evidence_registry(
    report: RCAReport,
) -> tuple[dict[str, EvidenceReference], list[dict[str, Any]]]:
    """Build evidence IDs using only RCA supporting evidence."""

    registry: dict[str, EvidenceReference] = {}
    compact_evidence: list[dict[str, Any]] = []
    seen_evidence: set[tuple[Any, ...]] = set()

    for hypothesis in report.hypotheses:
        for reference in hypothesis.supporting_evidence:
            key = (
                reference.source,
                reference.evidence_path,
                reference.observation,
                reference.observed_at,
            )

            if key in seen_evidence:
                continue

            seen_evidence.add(key)

            evidence_id = f"E{len(registry) + 1}"
            registry[evidence_id] = reference

            compact_evidence.append(
                {
                    "id": evidence_id,
                    "hypothesis_id": hypothesis.hypothesis_id,
                    "source": reference.source,
                    "evidence_path": reference.evidence_path,
                    "observation": reference.observation,
                    "observed_at": (
                        reference.observed_at.isoformat()
                        if reference.observed_at
                        else None
                    ),
                }
            )

    return registry, compact_evidence


def _compact_hypotheses(
    report: RCAReport,
) -> list[dict[str, Any]]:
    """Prepare concise RCA hypotheses for recommendation generation."""

    selected = [
        hypothesis
        for hypothesis in report.hypotheses
        if hypothesis.hypothesis_id == report.selected_hypothesis_id
    ]

    remaining = [
        hypothesis
        for hypothesis in report.hypotheses
        if hypothesis.hypothesis_id != report.selected_hypothesis_id
    ]

    ordered = selected + remaining

    return [
        {
            "hypothesis_id": item.hypothesis_id,
            "title": item.title,
            "explanation": item.explanation[:500],
            "confidence_level": item.confidence_level,
            "confidence_estimate": item.confidence_estimate,
            "missing_evidence": item.missing_evidence[:5],
        }
        for item in ordered[:2]
    ]


def _resolve_candidate(
    candidate: CandidateRecommendation,
    registry: dict[str, EvidenceReference],
    conclusion: RCAConclusion,
) -> dict[str, Any]:
    """Resolve candidate evidence IDs and enforce action restrictions."""

    definition = validate_action_for_rca(
        candidate.action_type,
        conclusion,
    )

    evidence_ids = candidate.supporting_evidence_ids

    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError(
            "Recommendation contains duplicate evidence IDs."
        )

    unknown_ids = sorted(set(evidence_ids) - set(registry))

    if unknown_ids:
        raise ValueError(
            f"Recommendation contains unknown evidence IDs: {unknown_ids}"
        )

    evidence = [
        registry[evidence_id]
        for evidence_id in evidence_ids
    ]

    if definition.requires_supporting_evidence and not evidence:
        raise ValueError(
            f"Action '{candidate.action_type.value}' requires "
            "supporting RCA evidence."
        )

    return {
        "action_type": candidate.action_type,
        "category": definition.category,
        "title": candidate.title,
        "description": candidate.description,
        "rationale": candidate.rationale,
        "supporting_evidence": evidence,
        "prerequisites": candidate.prerequisites,
        "expected_outcome": candidate.expected_outcome,
    }


def _diagnostic_candidates() -> list[CandidateRecommendation]:
    """Return validated diagnostic candidates without calling an LLM."""

    return [
        CandidateRecommendation(
            action_type="collect_diagnostics",
            title="Collect additional diagnostics",
            description=(
                "Collect additional telemetry, application logs, "
                "and relevant system diagnostics."
            ),
            rationale=(
                "The RCA report does not establish a sufficiently "
                "supported root cause."
            ),
            supporting_evidence_ids=[],
            prerequisites=[
                "Confirm diagnostic collection permissions.",
                "Identify the affected service and observation window.",
            ],
            expected_outcome=(
                "Obtain additional evidence for further investigation."
            ),
        ),
        CandidateRecommendation(
            action_type="monitor_service",
            title="Continue monitoring service health",
            description=(
                "Monitor relevant telemetry and service health "
                "for additional abnormal behavior."
            ),
            rationale=(
                "Further observations may help distinguish competing "
                "root-cause hypotheses."
            ),
            supporting_evidence_ids=[],
            prerequisites=[
                "Confirm monitoring coverage.",
            ],
            expected_outcome=(
                "Collect additional observations without modifying "
                "the affected service."
            ),
        ),
    ]


def generate_recommendation_candidates(
    report: RCAReport,
    incident_context: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Generate untrusted recommendation candidates from a validated RCA."""

    if not isinstance(report, RCAReport):
        raise TypeError("report must be an RCAReport.")

    if incident_context is not None and not isinstance(
        incident_context,
        dict,
    ):
        raise TypeError("incident_context must be a dictionary.")

    # Insufficient evidence never triggers an LLM recommendation call.
    if report.conclusion == RCAConclusion.INSUFFICIENT_EVIDENCE:
        diagnostic_candidates = _diagnostic_candidates()

        resolved = [
            _resolve_candidate(
                candidate,
                {},
                report.conclusion,
            )
            for candidate in diagnostic_candidates
        ]

        limitations = [
            "RCA evidence is insufficient; diagnostic recommendations only.",
            "Corrective and preventive actions were not generated.",
        ]

        return resolved, limitations

    registry, compact_evidence = _build_evidence_registry(report)

    # Without supporting evidence, avoid an LLM call and return
    # deterministic diagnostic recommendations instead.
    if not registry:
        diagnostic_candidates = _diagnostic_candidates()

        resolved = [
            _resolve_candidate(
                candidate,
                registry,
                report.conclusion,
            )
            for candidate in diagnostic_candidates
        ]

        limitations = list(report.limitations)
        limitations.append(
            "No supporting RCA evidence is available; "
            "only diagnostic recommendations were generated."
        )

        return (
            resolved,
            list(dict.fromkeys(limitations))[:10],
        )

    compact_payload = {
        "incident_id": report.incident_id,
        "rca_conclusion": report.conclusion.value,
        "rca_summary": report.summary[:500],
        "selected_hypothesis_id": report.selected_hypothesis_id,
        "hypotheses": _compact_hypotheses(report),
        "authoritative_supporting_evidence": compact_evidence[:20],
        "incident_context": {
            key: str(value)[:300]
            for key, value in (incident_context or {}).items()
            if key
            in {
                "service_name",
                "service",
                "severity",
                "incident_type",
                "description",
            }
            and value is not None
        },
        "rca_limitations": report.limitations[:5],
    }

    serialized_payload = json.dumps(
        compact_payload,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )

    system_prompt = """
You are a cautious cloud infrastructure remediation recommendation assistant.

Generate candidate recommendations based only on the supplied validated RCA.

RULES:
1. Return only predefined action types.
2. Never execute actions or provide shell commands.
3. Never invent telemetry values, logs, evidence, or timestamps.
4. Reference supporting evidence only through supplied evidence IDs.
5. Never create or modify evidence IDs.
6. Corrective recommendations require supporting authoritative evidence.
7. Only use the supplied supporting evidence as recommendation evidence.
8. Do not use retrieved knowledge as incident evidence.
9. Do not claim that temporal correlation proves causation.
10. For an INCONCLUSIVE RCA, communicate uncertainty and prefer
    low-risk diagnostic recommendations.
11. Never claim that an action is approved or has been executed.
12. Prefer reversible, low-impact recommendations.
13. Do not invent operational prerequisites or system capabilities.

ALLOWED ACTION TYPES:
- collect_diagnostics
- inspect_dependency
- increase_capacity
- rollback_deployment
- restart_service
- adjust_resource_limits
- review_configuration
- monitor_service

OUTPUT:
- Maximum five recommendations.
- Maximum three supporting evidence IDs per recommendation.
- Maximum five prerequisites per recommendation.
- Return only the required structured output.
"""

    human_prompt = f"""
Generate appropriate remediation recommendation candidates.

Consider the RCA conclusion, hypotheses, supporting evidence,
and limitations.

Do not overstate certainty.

INCIDENT DATA:
{serialized_payload}
"""

    llm = get_groq_llm()

    if hasattr(llm, "bind"):
        llm = llm.bind(max_tokens=2048)

    structured_llm = llm.with_structured_output(
        CandidateRecommendationOutput,
        method="function_calling",
    )

    output = structured_llm.invoke(
        [
            ("system", system_prompt),
            ("human", human_prompt),
        ]
    )

    if not isinstance(output, CandidateRecommendationOutput):
        output = CandidateRecommendationOutput.model_validate(output)

    resolved: list[dict[str, Any]] = []
    limitations = list(report.limitations)

    for index, candidate in enumerate(output.recommendations):
        try:
            resolved.append(
                _resolve_candidate(
                    candidate,
                    registry,
                    report.conclusion,
                )
            )
        except (TypeError, ValueError) as exc:
            limitations.append(
                f"Candidate {index + 1} rejected: {exc}"
            )

    limitations.extend(output.limitations)

    if not resolved:
        limitations.append(
            "No recommendation candidates passed validation."
        )

    return (
        resolved,
        list(dict.fromkeys(limitations))[:10],
    )
