
from datetime import datetime, timezone

from incident_copilot.ingestion.event_normalizer import (
    normalize_prediction,
)
from incident_copilot.ingestion.prediction_client import PredictionResult
from incident_copilot.schemas.incident import (
    IncidentSeverity,
    IncidentStatus,
)


def test_normalize_anomaly_prediction():
    result = PredictionResult(
        mse=0.0008,
        threshold=0.00035,
        prediction="Anomaly",
        is_anomaly=True,
    )

    incident = normalize_prediction(
        result=result,
        machine_id="machine-1-1",
        start_row=100,
        end_row=139,
    )

    assert incident is not None
    assert incident.machine_id == "machine-1-1"
    assert incident.status == IncidentStatus.OPEN
    assert incident.severity == IncidentSeverity.MEDIUM
    assert len(incident.evidence) == 1


def test_normal_prediction_does_not_create_incident():
    result = PredictionResult(
        mse=0.0001,
        threshold=0.00035,
        prediction="Normal",
        is_anomaly=False,
    )

    incident = normalize_prediction(
        result=result,
        machine_id="machine-1-1",
        start_row=100,
        end_row=139,
    )

    assert incident is None


def test_normalized_incident_preserves_ml_evidence():
    result = PredictionResult(
        mse=0.0008,
        threshold=0.00035,
        prediction="Anomaly",
        is_anomaly=True,
    )

    incident = normalize_prediction(
        result=result,
        machine_id="machine-1-1",
        start_row=100,
        end_row=139,
    )

    evidence = incident.evidence[0]

    assert evidence.mse == 0.0008
    assert evidence.threshold == 0.00035
    assert evidence.start_row == 100
    assert evidence.end_row == 139


def test_normalizer_preserves_detection_timestamp():
    timestamp = datetime(2026, 12, 25, 10, 30, tzinfo=timezone.utc)

    result = PredictionResult(
        mse=0.0008,
        threshold=0.00035,
        prediction="Anomaly",
        is_anomaly=True,
    )

    incident = normalize_prediction(
        result=result,
        machine_id="machine-1-1",
        start_row=100,
        end_row=139,
        detected_at=timestamp,
    )

    assert incident.first_seen == timestamp
    assert incident.last_seen == timestamp
    assert incident.evidence[0].detected_at == timestamp
