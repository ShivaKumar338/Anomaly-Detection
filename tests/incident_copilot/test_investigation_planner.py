
import pytest

from incident_copilot.investigation.planner import (
    create_investigation_plan,
    investigation_planner_node,
)


@pytest.fixture
def cpu_incident_context():
    return {
        "incident_id": "incident-001",
        "machine_id": "machine-1-1",
        "severity": "high",
        "title": "CPU anomaly detected",
        "description": "Unusual CPU utilization detected.",
        "evidence": [
            {
                "mse": 0.0008,
                "threshold": 0.00035,
                "start_row": 100,
                "end_row": 139,
            }
        ],
    }


def test_planner_creates_general_investigation_tasks(cpu_incident_context):
    plan = create_investigation_plan(cpu_incident_context)

    assert any("telemetry" in task.lower() for task in plan)
    assert any("logs" in task.lower() for task in plan)


def test_planner_detects_cpu_related_investigation(cpu_incident_context):
    plan = create_investigation_plan(cpu_incident_context)

    assert any("cpu utilization" in task.lower() for task in plan)


def test_planner_prioritizes_high_severity(cpu_incident_context):
    plan = create_investigation_plan(cpu_incident_context)

    assert any("severity" in task.lower() for task in plan)


def test_planner_includes_evidence_correlation(cpu_incident_context):
    plan = create_investigation_plan(cpu_incident_context)

    assert any("thresholds" in task.lower() for task in plan)


def test_planner_handles_memory_incident(cpu_incident_context):
    cpu_incident_context["title"] = "Memory anomaly detected"
    cpu_incident_context["description"] = "Unusual RAM utilization."

    plan = create_investigation_plan(cpu_incident_context)

    assert any("memory utilization" in task.lower() for task in plan)


def test_planner_handles_disk_incident(cpu_incident_context):
    cpu_incident_context["title"] = "Disk anomaly detected"
    cpu_incident_context["description"] = "Unusual disk I/O activity."

    plan = create_investigation_plan(cpu_incident_context)

    assert any("disk utilization" in task.lower() for task in plan)


def test_planner_rejects_empty_context():
    with pytest.raises(ValueError, match="incident_context cannot be empty"):
        create_investigation_plan({})


def test_planner_node_updates_investigation_state(cpu_incident_context):
    state = {
        "incident_id": "incident-001",
        "incident_context": cpu_incident_context,
        "investigation_plan": [],
        "collected_evidence": [],
        "investigation_status": "pending",
        "errors": [],
    }

    result = investigation_planner_node(state)

    assert result["investigation_status"] == "in_progress"
    assert len(result["investigation_plan"]) >= 2

    # LangGraph nodes return only the fields they update.
    assert "errors" not in result


def test_planner_node_handles_invalid_state():
    state = {
        "incident_id": "incident-001",
        "incident_context": {},
        "investigation_plan": [],
        "collected_evidence": [],
        "investigation_status": "pending",
        "errors": [],
    }

    result = investigation_planner_node(state)

    assert result["investigation_status"] == "failed"
    assert result["investigation_plan"] == []
    assert len(result["errors"]) == 1
    assert "Investigation planning failed" in result["errors"][0]
