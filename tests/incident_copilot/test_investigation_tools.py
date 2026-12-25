
import pytest

from incident_copilot.investigation.tools import inspect_anomaly_evidence


@pytest.fixture
def incident_context():
    return {
        "incident_id": "incident-001",
        "machine_id": "machine-1-1",
        "evidence": [
            {
                "mse": 0.0008,
                "threshold": 0.00035,
                "model_name": "lstm_autoencoder",
                "sequence_length": 40,
                "start_row": 100,
                "end_row": 139,
                "detected_at": "2026-12-25T10:30:00+00:00",
            },
            {
                "mse": 0.0009,
                "threshold": 0.00035,
                "model_name": "lstm_autoencoder",
                "sequence_length": 40,
                "start_row": 110,
                "end_row": 149,
                "detected_at": "2026-12-25T10:31:00+00:00",
            },
        ],
    }


def test_inspect_anomaly_evidence_returns_all_evidence(incident_context):
    result = inspect_anomaly_evidence(incident_context)

    assert result["collection_status"] == "completed"
    assert result["source"] == "anomaly_detection_model"
    assert result["incident_id"] == "incident-001"
    assert result["machine_id"] == "machine-1-1"
    assert result["evidence_count"] == 2


def test_inspect_anomaly_evidence_preserves_model_details(incident_context):
    result = inspect_anomaly_evidence(incident_context)

    evidence = result["evidence"][0]

    assert evidence["mse"] == 0.0008
    assert evidence["threshold"] == 0.00035
    assert evidence["model_name"] == "lstm_autoencoder"
    assert evidence["sequence_length"] == 40
    assert evidence["start_row"] == 100
    assert evidence["end_row"] == 139
    assert evidence["detected_at"] == "2026-12-25T10:30:00+00:00"


def test_inspect_anomaly_evidence_checks_threshold(incident_context):
    result = inspect_anomaly_evidence(incident_context)

    assert all(
        item["exceeded_threshold"]
        for item in result["evidence"]
    )

    assert result["summary"]["windows_exceeding_threshold"] == 2


def test_inspect_anomaly_evidence_rejects_empty_context():
    with pytest.raises(ValueError, match="incident_context cannot be empty"):
        inspect_anomaly_evidence({})


def test_inspect_anomaly_evidence_rejects_missing_evidence():
    context = {
        "incident_id": "incident-001",
        "machine_id": "machine-1-1",
        "evidence": [],
    }

    with pytest.raises(ValueError, match="Incident contains no anomaly evidence"):
        inspect_anomaly_evidence(context)


def test_inspect_anomaly_evidence_rejects_invalid_evidence_item():
    context = {
        "incident_id": "incident-001",
        "machine_id": "machine-1-1",
        "evidence": ["invalid"],
    }

    with pytest.raises(ValueError, match="Each evidence item must be a dictionary"):
        inspect_anomaly_evidence(context)


def test_inspect_anomaly_evidence_rejects_missing_mse():
    context = {
        "incident_id": "incident-001",
        "machine_id": "machine-1-1",
        "evidence": [
            {
                "threshold": 0.00035,
            }
        ],
    }

    with pytest.raises(ValueError, match="Evidence must contain mse and threshold"):
        inspect_anomaly_evidence(context)
