
from datetime import datetime, timezone

from incident_copilot.investigation.workflow import (
    create_investigation_workflow,
)
from incident_copilot.schemas.incident import (
    AnomalyEvidence,
    Incident,
    IncidentStatus,
)
from incident_copilot.storage.database import initialize_database
from incident_copilot.storage.incident_repository import IncidentRepository


def create_test_repository(tmp_path):
    database_path = tmp_path / "workflow_test.db"
    initialize_database(database_path)
    return IncidentRepository(database_path=database_path)


def create_test_incident():
    detected_at = datetime.now(timezone.utc)

    evidence = AnomalyEvidence(
        mse=0.002,
        threshold=0.00035,
        model_name="lstm_autoencoder",
        sequence_length=40,
        start_row=100,
        end_row=139,
        detected_at=detected_at,
    )

    return Incident(
        incident_id="workflow-test-incident",
        machine_id="machine-01",
        title="High CPU utilization anomaly",
        description="An anomaly was detected during high CPU utilization.",
        severity="high",
        status=IncidentStatus.OPEN,
        evidence=[evidence],
        first_seen=detected_at,
        last_seen=detected_at,
    )


def create_initial_state(incident_id):
    return {
        "incident_id": incident_id,
        "incident_context": {},
        "investigation_plan": [],
        "collected_evidence": [],
        "telemetry_records": [
            {
                "cpu_r": 0.8,
                "load_1": 0.7,
                "load_5": 0.6,
                "mem_u": 0.5,
                "disk_q": 0.2,
                "disk_r": 0.1,
                "disk_w": 0.1,
                "disk_u": 0.3,
                "eth1_fi": 0.4,
                "eth1_fo": 0.4,
                "tcp_timeouts": 0.0,
            }
        ],
        "telemetry_thresholds": {},
        "log_records": [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "level": "WARNING",
                "message": "CPU utilization is unusually high.",
            },
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "level": "ERROR",
                "message": "Service response time exceeded the limit.",
            },
        ],
        "log_start_time": None,
        "log_end_time": None,
        "anomaly_evidence_status": "pending",
        "telemetry_evidence_status": "pending",
        "log_evidence_status": "pending",
        "investigation_status": "pending",
        "errors": [],
    }


def test_workflow_completes_all_investigation_stages(tmp_path):
    repository = create_test_repository(tmp_path)
    repository.save(create_test_incident())

    workflow = create_investigation_workflow(repository)

    result = workflow.invoke(
        create_initial_state("workflow-test-incident")
    )

    assert result["investigation_status"] == "completed"
    assert result["investigation_plan"]

    assert result["anomaly_evidence_status"] == "completed"
    assert result["telemetry_evidence_status"] == "completed"
    assert result["log_evidence_status"] == "completed"

    sources = {
        item["source"] for item in result["collected_evidence"]
    }

    assert sources == {
        "anomaly_detection_model",
        "telemetry_records",
        "system_logs",
    }

    assert len(result["collected_evidence"]) == 3
    assert result["errors"] == []


def test_workflow_completes_when_optional_sources_are_unavailable(tmp_path):
    repository = create_test_repository(tmp_path)
    repository.save(create_test_incident())

    workflow = create_investigation_workflow(repository)
    state = create_initial_state("workflow-test-incident")

    state["telemetry_records"] = []
    state["log_records"] = []

    result = workflow.invoke(state)

    assert result["investigation_status"] == "completed"

    assert result["anomaly_evidence_status"] == "completed"
    assert result["telemetry_evidence_status"] == "unavailable"
    assert result["log_evidence_status"] == "unavailable"

    assert len(result["collected_evidence"]) == 1
    assert result["errors"] == []


def test_workflow_fails_when_incident_does_not_exist(tmp_path):
    repository = create_test_repository(tmp_path)
    workflow = create_investigation_workflow(repository)

    result = workflow.invoke(
        create_initial_state("missing-incident")
    )

    assert result["investigation_status"] == "failed"
    assert result["collected_evidence"] == []

    assert any(
        "Incident context loading failed" in error
        for error in result["errors"]
    )
