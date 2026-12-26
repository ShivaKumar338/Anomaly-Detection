
from langgraph.graph import END, START, StateGraph

from incident_copilot.rca.agents import (
    evidence_correlation_agent,
    evidence_validation_agent,
    hypothesis_generation_agent,
    rca_finalizer_agent,
    reasoning_agent,
)
from incident_copilot.rca.state import RCAState


def should_continue_after_correlation(state: RCAState) -> str:
    if state.get("rca_status") == "failed":
        return "finalize"

    return "generate_hypotheses"


def should_continue_after_hypotheses(state: RCAState) -> str:
    if state.get("rca_status") == "failed":
        return "finalize"

    return "reason"


def should_continue_after_reasoning(state: RCAState) -> str:
    if state.get("rca_status") == "failed":
        return "finalize"

    return "validate"


def should_continue_after_validation(state: RCAState) -> str:
    if state.get("rca_status") == "failed":
        return "finalize"

    return "finalize"


def create_rca_workflow():
    """
    Build and compile the independent RCA LangGraph workflow.

    This workflow consumes evidence collected by Phase 2.
    It does not recollect evidence or execute remediation.
    """

    builder = StateGraph(RCAState)

    builder.add_node(
        "correlate_evidence",
        evidence_correlation_agent,
    )

    builder.add_node(
        "generate_hypotheses",
        hypothesis_generation_agent,
    )

    builder.add_node(
        "reason",
        reasoning_agent,
    )

    builder.add_node(
        "validate",
        evidence_validation_agent,
    )

    builder.add_node(
        "finalize",
        rca_finalizer_agent,
    )

    builder.add_edge(START, "correlate_evidence")

    builder.add_conditional_edges(
        "correlate_evidence",
        should_continue_after_correlation,
        {
            "generate_hypotheses": "generate_hypotheses",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "generate_hypotheses",
        should_continue_after_hypotheses,
        {
            "reason": "reason",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "reason",
        should_continue_after_reasoning,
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
