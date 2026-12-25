
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from incident_copilot.schemas.incident import (
    AnomalyEvidence,
    Incident,
    IncidentSeverity,
    IncidentStatus,
)


def make_evidence():
    return AnomalyEvidence(
        mse=0.0008,
        threshold=0.00035,
        start_row=100,
        end_row=139,
    )


def make_incident():
    now = datetime.now(timezone.utc)

    return Incident(
        machine_id="machine-1-1",
        title="LSTM anomaly detected",
        description="Anomalous reconstruction error detected.",
        severity=IncidentSeverity.HIGH,
        evidence=[make_evidence()],
        first_seen=now,
        last_seen=now,
    )


def test_create_valid_anomaly_evidence():
    evidence = make_evidence()

    assert evidence.mse == 0.0008
    assert evidence.end_row == 139


def test_reject_anomaly_below_threshold():
    with pytest.raises(ValidationError):
        AnomalyEvidence(
            mse=0.0002,
            threshold=0.00035,
            start_row=100,
            end_row=139,
        )


def test_reject_invalid_window():
    with pytest.raises(ValidationError):
        AnomalyEvidence(
            mse=0.0008,
            threshold=0.00035,
            start_row=140,
            end_row=100,
        )


def test_create_valid_incident():
    incident = make_incident()

    assert incident.machine_id == "machine-1-1"
    assert incident.status == IncidentStatus.OPEN
    assert incident.severity == IncidentSeverity.HIGH
    assert len(incident.evidence) == 1


def test_incident_generates_unique_ids():
    first = make_incident()
    second = make_incident()

    assert first.incident_id != second.incident_id


def test_reject_incident_without_evidence():
    now = datetime.now(timezone.utc)

    with pytest.raises(ValidationError):
        Incident(
            machine_id="machine-1-1",
            title="Missing evidence",
            evidence=[],
            first_seen=now,
            last_seen=now,
        )
