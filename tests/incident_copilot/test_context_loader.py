import pytest
from datetime import datetime, timezone

from incident_copilot.investigation.context_loader import (
    IncidentNotFoundError,
    load_incident_context,
)
from incident_copilot.schemas.incident import (
    AnomalyEvidence,
    Incident,
    IncidentSeverity,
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


def test_load_existing_incident(repository, sample_incident):
    repository.save(sample_incident)

    context = load_incident_context(
        sample_incident.incident_id,
        repository,
    )

    assert context["incident_id"] == sample_incident.incident_id
    assert context["machine_id"] == "machine-1-1"
    assert context["severity"] == "high"
    assert context["title"] == "CPU anomaly detected"


def test_context_includes_serialized_evidence(repository, sample_incident):
    repository.save(sample_incident)

    context = load_incident_context(
        sample_incident.incident_id,
        repository,
    )

    assert len(context["evidence"]) == 1
    assert context["evidence"][0]["mse"] == 0.0008
    assert context["evidence"][0]["threshold"] == 0.00035
    assert context["evidence"][0]["start_row"] == 100
    assert context["evidence"][0]["end_row"] == 139
    assert isinstance(context["evidence"][0]["detected_at"], str)


def test_missing_incident_raises_error(repository):
    with pytest.raises(IncidentNotFoundError):
        load_incident_context("does-not-exist", repository)


def test_empty_incident_id_is_rejected(repository):
    with pytest.raises(ValueError, match="incident_id cannot be empty"):
        load_incident_context("   ", repository)