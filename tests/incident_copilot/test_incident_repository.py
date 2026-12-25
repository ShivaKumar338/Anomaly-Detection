
import pytest
from datetime import datetime, timezone

from incident_copilot.schemas.incident import (
    AnomalyEvidence,
    Incident,
    IncidentSeverity,
    IncidentStatus,
)
from incident_copilot.storage.database import initialize_database
from incident_copilot.storage.incident_repository import IncidentRepository


@pytest.fixture
def repository(tmp_path):
    database_path = tmp_path / "test_incidents.db"

    initialize_database(database_path)

    return IncidentRepository(database_path=database_path)


@pytest.fixture
def sample_incident():
    now = datetime.now(timezone.utc)

    evidence = AnomalyEvidence(
        mse=0.0008,
        threshold=0.00035,
        start_row=100,
        end_row=139,
        detected_at=now,
    )

    return Incident(
        machine_id="machine-1-1",
        severity=IncidentSeverity.HIGH,
        title="CPU anomaly detected",
        description="Unusual reconstruction error detected.",
        evidence=[evidence],
        first_seen=now,
        last_seen=now,
    )


def test_save_and_retrieve_incident(repository, sample_incident):
    repository.save(sample_incident)

    retrieved = repository.get_by_id(sample_incident.incident_id)

    assert retrieved is not None
    assert retrieved.incident_id == sample_incident.incident_id
    assert retrieved.machine_id == sample_incident.machine_id
    assert retrieved.severity == sample_incident.severity
    assert retrieved.status == sample_incident.status
    assert retrieved.evidence[0].mse == 0.0008
    assert retrieved.evidence[0].threshold == 0.00035


def test_get_nonexistent_incident(repository):
    result = repository.get_by_id("does-not-exist")

    assert result is None


def test_list_incidents(repository, sample_incident):
    repository.save(sample_incident)

    incidents = repository.list_all()

    assert len(incidents) == 1
    assert incidents[0].incident_id == sample_incident.incident_id


def test_filter_incidents_by_machine(repository, sample_incident):
    repository.save(sample_incident)

    incidents = repository.list_all(machine_id="machine-1-1")

    assert len(incidents) == 1
    assert all(
        incident.machine_id == "machine-1-1"
        for incident in incidents
    )


def test_filter_incidents_by_status(repository, sample_incident):
    repository.save(sample_incident)

    incidents = repository.list_all(
        status=IncidentStatus.OPEN
    )

    assert len(incidents) == 1
    assert incidents[0].status == IncidentStatus.OPEN


def test_update_incident_status(repository, sample_incident):
    repository.save(sample_incident)

    updated = repository.update_status(
        sample_incident.incident_id,
        IncidentStatus.INVESTIGATING,
    )

    assert updated is not None
    assert updated.status == IncidentStatus.INVESTIGATING
    assert updated.updated_at >= sample_incident.updated_at


def test_update_nonexistent_incident(repository):
    result = repository.update_status(
        "does-not-exist",
        IncidentStatus.RESOLVED,
    )

    assert result is None


def test_invalid_status_is_rejected(repository, sample_incident):
    repository.save(sample_incident)

    with pytest.raises(ValueError):
        repository.update_status(
            sample_incident.incident_id,
            "invalid_status",
        )


def test_invalid_status_filter_is_rejected(repository):
    with pytest.raises(ValueError):
        repository.list_all(status="invalid_status")


def test_invalid_pagination_is_rejected(repository):
    with pytest.raises(ValueError):
        repository.list_all(limit=0)

    with pytest.raises(ValueError):
        repository.list_all(offset=-1)


def test_repository_uses_isolated_database(repository, sample_incident):
    repository.save(sample_incident)

    assert repository.get_by_id(sample_incident.incident_id) is not None
