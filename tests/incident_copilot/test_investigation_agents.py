
from datetime import datetime, timezone

import pytest

from incident_copilot.investigation.agents import (
    anomaly_evidence_agent,
    create_context_agent,
    investigation_finalizer_agent,
    log_evidence_agent,
    planning_agent,
    telemetry_evidence_agent,
)
from incident_copilot.investigation.state import InvestigationState
from incident_copilot.storage.database import initialize_database
from incident_copilot.storage.incident_repository import IncidentRepository
from incident_copilot.schemas.incident import Incident, AnomalyEvidence


@pytest.fixture
def repository(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)
    return IncidentRepository(database_path=database_path)


@pytest.fixture
def incident_context():
    now = datetime.now(timezone.utc)

    return {
        "incident_id": "test-incident-1",
        "machine_id": "machine-1",
        "severity": "high",
        "status": "open",
        "title": "CPU utilization anomaly",
        "description": "Unusual CPU behavior detected",
        "evidence": [
            {
                "mse": 0.001,
                "threshold": 0.00035,
                "model_name": "lstm_autoencoder",
                "sequence_length": 40,
                "start_row": 100,
                "end_row": 139,
                "detected_at": now.isoformat(),
            }
        ],
        "first_seen": now.isoformat(),
        "last_seen": now.isoformat(),
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
    }


@pytest.fixture
def base_state(incident_context):
    return {
        "incident_id": incident_context["incident_id"],
        "incident_context": incident_context,
        "investigation_plan": [],
        "collected_evidence": [],
        "telemetry_records": [],
        "telemetry_thresholds": {},
        "log_records": [],
        "log_start_time": None,
        "log_end_time": None,
        "anomaly_evidence_status": "pending",
        "telemetry_evidence_status": "pending",
        "log_evidence_status": "pending",
        "investigation_status": "pending",
        "errors": [],
    }


def test_context_agent_loads_incident(repository, incident_context):
    now = datetime.fromisoformat(incident_context["first_seen"])

    incident = Incident(
        incident_id=incident_context["incident_id"],
        machine_id="machine-1",
        severity="high",
        title="CPU utilization anomaly",
        description="Unusual CPU behavior detected",
        evidence=[
            AnomalyEvidence(
                mse=0.001,
                threshold=0.00035,
                start_row=100,
                end_row=139,
                detected_at=now,
            )
        ],
        first_seen=now,
        last_seen=now,
    )

    repository.save(incident)

    agent = create_context_agent(repository)

    result = agent({
        "incident_id": incident.incident_id,
        "errors": [],
    })

    assert result["incident_context"]["incident_id"] == incident.incident_id
    assert result["investigation_status"] == "in_progress"


def test_context_agent_handles_missing_incident(repository):
    agent = create_context_agent(repository)

    result = agent({
        "incident_id": "missing-incident",
        "errors": [],
    })

    assert result["investigation_status"] == "failed"
    assert "Incident context loading failed" in result["errors"][0]


def test_planning_agent_creates_plan(base_state):
    result = planning_agent(base_state)

    assert result["investigation_status"] == "in_progress"
    assert len(result["investigation_plan"]) > 0


def test_anomaly_agent_collects_evidence(base_state):
    result = anomaly_evidence_agent(base_state)

    assert result["anomaly_evidence_status"] == "completed"
    assert len(result["collected_evidence"]) == 1
    assert result["collected_evidence"][0]["source"] == (
        "anomaly_detection_model"
    )


def test_telemetry_agent_collects_evidence(base_state):
    base_state["telemetry_records"] = [
        {feature: 0.1 for feature in (
            "cpu_r", "load_1", "load_5", "mem_u",
            "disk_q", "disk_r", "disk_w", "disk_u",
            "eth1_fi", "eth1_fo", "tcp_timeouts",
        )}
    ]

    result = telemetry_evidence_agent(base_state)

    assert result["telemetry_evidence_status"] == "completed"
    assert result["collected_evidence"][0]["source"] == "telemetry_records"


def test_telemetry_agent_handles_unavailable_source(base_state):
    result = telemetry_evidence_agent(base_state)

    assert result["telemetry_evidence_status"] == "unavailable"


def test_log_agent_collects_evidence(base_state):
    base_state["log_records"] = [
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": "ERROR",
            "message": "Database connection failed",
        }
    ]

    result = log_evidence_agent(base_state)

    assert result["log_evidence_status"] == "completed"
    assert result["collected_evidence"][0]["source"] == "system_logs"


def test_log_agent_handles_unavailable_source(base_state):
    result = log_evidence_agent(base_state)

    assert result["log_evidence_status"] == "unavailable"


def test_finalizer_completes_successful_investigation(base_state):
    base_state.update({
        "anomaly_evidence_status": "completed",
        "telemetry_evidence_status": "unavailable",
        "log_evidence_status": "completed",
    })

    result = investigation_finalizer_agent(base_state)

    assert result["investigation_status"] == "completed"


def test_finalizer_fails_when_source_fails(base_state):
    base_state.update({
        "anomaly_evidence_status": "completed",
        "telemetry_evidence_status": "failed",
        "log_evidence_status": "unavailable",
    })

    result = investigation_finalizer_agent(base_state)

    assert result["investigation_status"] == "failed"


def test_finalizer_fails_when_source_is_pending(base_state):
    base_state.update({
        "anomaly_evidence_status": "completed",
        "telemetry_evidence_status": "pending",
        "log_evidence_status": "unavailable",
    })

    result = investigation_finalizer_agent(base_state)

    assert result["investigation_status"] == "failed"
