
from typing import Any

from langgraph.graph import END, START, StateGraph

from incident_copilot.investigation.agents import (
    anomaly_evidence_agent,
    create_context_agent,
    investigation_finalizer_agent,
    log_evidence_agent,
    planning_agent,
    telemetry_evidence_agent,
)
from incident_copilot.investigation.state import InvestigationState
from incident_copilot.storage.incident_repository import IncidentRepository


def should_continue_after_context(
    state: InvestigationState,
) -> str:
    if state.get("investigation_status") == "failed":
        return "finalize"

    return "plan"


def should_continue_after_planning(
    state: InvestigationState,
) -> str:
    if state.get("investigation_status") == "failed":
        return "finalize"

    return "collect_anomaly"


def create_investigation_workflow(
    repository: IncidentRepository,
):
    """
    Build and compile the LangGraph investigation workflow.

    The repository is injected so the workflow does not create
    or manage database connections itself.
    """

    builder = StateGraph(InvestigationState)

    builder.add_node(
        "load_context",
        create_context_agent(repository),
    )

    builder.add_node(
        "plan_investigation",
        planning_agent,
    )

    builder.add_node(
        "collect_anomaly",
        anomaly_evidence_agent,
    )

    builder.add_node(
        "collect_telemetry",
        telemetry_evidence_agent,
    )

    builder.add_node(
        "collect_logs",
        log_evidence_agent,
    )

    builder.add_node(
        "finalize",
        investigation_finalizer_agent,
    )

    builder.add_edge(START, "load_context")

    builder.add_conditional_edges(
        "load_context",
        should_continue_after_context,
        {
            "plan": "plan_investigation",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "plan_investigation",
        should_continue_after_planning,
        {
            "collect_anomaly": "collect_anomaly",
            "finalize": "finalize",
        },
    )

    builder.add_edge("collect_anomaly", "collect_telemetry")
    builder.add_edge("collect_telemetry", "collect_logs")
    builder.add_edge("collect_logs", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile()
