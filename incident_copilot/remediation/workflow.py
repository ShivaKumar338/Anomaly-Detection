
from typing import Any

from langgraph.graph import END, START, StateGraph

from incident_copilot.remediation.recommendation_agent import (
    generate_recommendation_candidates,
)
from incident_copilot.remediation.risk_assessor import (
    assess_recommendation_risk,
)
from incident_copilot.remediation.rollback_planner import (
    create_rollback_plan,
)
from incident_copilot.remediation.schemas import (
    RecommendationCategory,
    RemediationPlan,
    RemediationPlanStatus,
    RemediationRecommendation,
)
from incident_copilot.remediation.state import RemediationState
from incident_copilot.remediation.validator import (
    validate_recommendations,
)


def recommendation_generation_agent(
    state: RemediationState,
) -> dict[str, Any]:
    """Generate recommendation candidates from the validated RCA report."""
    try:
        report = state["rca_report"]

        candidates, limitations = generate_recommendation_candidates(
            report,
            state.get("incident_context", {}),
        )

        return {
            "candidate_recommendations": candidates,
            "limitations": list(
                dict.fromkeys(
                    state.get("limitations", []) + limitations
                )
            ),
            "remediation_status": "generating",
        }

    except Exception as exc:  # noqa: BLE001
        return {
            "candidate_recommendations": [],
            "errors": state.get("errors", [])
            + [f"Recommendation generation failed: {exc}"],
            "remediation_status": "failed",
        }


def risk_assessment_agent(
    state: RemediationState,
) -> dict[str, Any]:
    """Assign deterministic risk metadata to recommendation candidates."""
    if state.get("remediation_status") == "failed":
        return {}

    report = state["rca_report"]
    incident_context = state.get("incident_context", {})

    assessed_candidates: list[dict[str, Any]] = []
    errors = list(state.get("errors", []))

    for index, candidate in enumerate(
        state.get("candidate_recommendations", [])
    ):
        try:
            assessed_candidate = dict(candidate)

            assessed_candidate["risk_assessment"] = (
                assess_recommendation_risk(
                    action_type=assessed_candidate["action_type"],
                    rca_conclusion=report.conclusion,
                    incident_context=incident_context,
                )
            )

            assessed_candidates.append(assessed_candidate)

        except (KeyError, TypeError, ValueError) as exc:
            errors.append(
                f"Risk assessment failed for candidate {index + 1}: {exc}"
            )

    return {
        "candidate_recommendations": assessed_candidates,
        "errors": errors,
        "remediation_status": "assessed",
    }


def rollback_planning_agent(
    state: RemediationState,
) -> dict[str, Any]:
    """Attach deterministic rollback plans and build recommendation models."""
    if state.get("remediation_status") == "failed":
        return {}

    recommendations: list[RemediationRecommendation] = []
    errors = list(state.get("errors", []))

    for index, candidate in enumerate(
        state.get("candidate_recommendations", [])
    ):
        try:
            planned_candidate = dict(candidate)

            rollback_plan = create_rollback_plan(
                action_type=planned_candidate["action_type"],
                category=planned_candidate["category"],
            )

            planned_candidate["rollback_plan"] = rollback_plan

            recommendations.append(
                RemediationRecommendation.model_validate(
                    planned_candidate
                )
            )

        except (KeyError, TypeError, ValueError) as exc:
            errors.append(
                f"Rollback planning failed for candidate {index + 1}: {exc}"
            )

    return {
        "recommendations": recommendations,
        "errors": errors,
        "remediation_status": "planned",
    }


def recommendation_validation_agent(
    state: RemediationState,
) -> dict[str, Any]:
    """Validate recommendations against RCA and remediation policies."""
    if state.get("remediation_status") == "failed":
        return {}

    report = state["rca_report"]

    try:
        valid_recommendations, validation_errors = (
            validate_recommendations(
                state.get("recommendations", []),
                report.conclusion,
            )
        )

        return {
            "recommendations": valid_recommendations,
            "validation_errors": (
                state.get("validation_errors", [])
                + validation_errors
            ),
            "remediation_status": "validated",
        }

    except (TypeError, ValueError) as exc:
        return {
            "recommendations": [],
            "errors": state.get("errors", [])
            + [f"Recommendation validation failed: {exc}"],
            "remediation_status": "failed",
        }


def remediation_finalizer_agent(
    state: RemediationState,
) -> dict[str, Any]:
    """Build the final remediation plan without executing any action."""
    report = state["rca_report"]

    recommendations = state.get("recommendations", [])

    limitations = list(state.get("limitations", []))
    validation_errors = list(state.get("validation_errors", []))
    errors = list(state.get("errors", []))

    limitations.extend(validation_errors)

    if errors or not recommendations:
        status = RemediationPlanStatus.BLOCKED
        recommendations = []

        if not errors and not state.get("candidate_recommendations"):
            limitations.append(
                "No recommendation candidates were generated."
            )

        if not recommendations and not limitations:
            limitations.append(
                "No recommendations passed the remediation workflow."
            )

    elif all(
        item.category == RecommendationCategory.DIAGNOSTIC
        for item in recommendations
    ):
        status = RemediationPlanStatus.DIAGNOSTIC_ONLY

    else:
        status = RemediationPlanStatus.READY

    plan = RemediationPlan(
        incident_id=report.incident_id,
        rca_conclusion=report.conclusion,
        status=status,
        recommendations=recommendations,
        limitations=list(dict.fromkeys(limitations))[:20],
    )

    return {
        "remediation_plan": plan,
        "remediation_status": (
            "failed" if errors else "completed"
        ),
        "limitations": list(dict.fromkeys(limitations))[:20],
    }


def should_continue_after_generation(
    state: RemediationState,
) -> str:
    if state.get("remediation_status") == "failed":
        return "finalize"

    return "assess_risk"


def should_continue_after_risk_assessment(
    state: RemediationState,
) -> str:
    if state.get("remediation_status") == "failed":
        return "finalize"

    return "plan_rollback"


def should_continue_after_rollback_planning(
    state: RemediationState,
) -> str:
    if state.get("remediation_status") == "failed":
        return "finalize"

    return "validate"


def should_continue_after_validation(
    state: RemediationState,
) -> str:
    if state.get("remediation_status") == "failed":
        return "finalize"

    return "finalize"


def create_remediation_workflow():
    """Build and compile the independent remediation LangGraph workflow."""
    builder = StateGraph(RemediationState)

    builder.add_node(
        "generate_recommendations",
        recommendation_generation_agent,
    )

    builder.add_node(
        "assess_risk",
        risk_assessment_agent,
    )

    builder.add_node(
        "plan_rollback",
        rollback_planning_agent,
    )

    builder.add_node(
        "validate",
        recommendation_validation_agent,
    )

    builder.add_node(
        "finalize",
        remediation_finalizer_agent,
    )

    builder.add_edge(START, "generate_recommendations")

    builder.add_conditional_edges(
        "generate_recommendations",
        should_continue_after_generation,
        {
            "assess_risk": "assess_risk",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "assess_risk",
        should_continue_after_risk_assessment,
        {
            "plan_rollback": "plan_rollback",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "plan_rollback",
        should_continue_after_rollback_planning,
        {
            "validate": "validate",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "validate",
        should_continue_after_validation,
        {
            "finalize": "finalize",
        },
    )

    builder.add_edge("finalize", END)

    return builder.compile()
