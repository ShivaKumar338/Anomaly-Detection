
import pytest
from datetime import datetime, timezone

from incident_copilot.ingestion.prediction_client import PredictionResult
from incident_copilot.schemas.incident import IncidentStatus
from incident_copilot.services.incident_intake import IncidentIntakeService
from incident_copilot.storage.database import initialize_database
from incident_copilot.storage.incident_repository import IncidentRepository


@pytest.fixture
def repository(tmp_path):
    database_path = tmp_path / "test_intake.db"
    initialize_database(database_path)

    return IncidentRepository(database_path=database_path)


@pytest.fixture
def intake_service(repository):
    return IncidentIntakeService(repository=repository)


def anomaly_prediction(mse=0.0008):
    return PredictionResult(
        mse=mse,
        threshold=0.00035,
        prediction="Anomaly",
        is_anomaly=True,
    )


def normal_prediction():
    return PredictionResult(
        mse=0.0001,
        threshold=0.00035,
        prediction="Normal",
        is_anomaly=False,
    )


def test_normal_predictions_create_no_incidents(intake_service):
    predictions = [
        (normal_prediction(), 0, 39),
        (normal_prediction(), 10, 49),
    ]

    incidents = intake_service.process_batch(
        machine_id="machine-1-1",
        predictions=predictions,
    )

    assert incidents == []
    assert intake_service.repository.list_all() == []


def test_single_anomaly_creates_one_incident(intake_service):
    predictions = [
        (anomaly_prediction(), 0, 39),
    ]

    incidents = intake_service.process_batch(
        machine_id="machine-1-1",
        predictions=predictions,
    )

    assert len(incidents) == 1
    assert incidents[0].machine_id == "machine-1-1"
    assert len(incidents[0].evidence) == 1


def test_overlapping_anomalies_are_grouped_and_saved_once(
    intake_service,
):
    predictions = [
        (anomaly_prediction(0.0008), 0, 39),
        (anomaly_prediction(0.0009), 10, 49),
        (anomaly_prediction(0.0010), 20, 59),
    ]

    incidents = intake_service.process_batch(
        machine_id="machine-1-1",
        predictions=predictions,
    )

    assert len(incidents) == 1
    assert len(incidents[0].evidence) == 3

    stored_incidents = intake_service.repository.list_all()

    assert len(stored_incidents) == 1
    assert len(stored_incidents[0].evidence) == 3


def test_non_overlapping_anomalies_remain_separate(
    repository,
):
    service = IncidentIntakeService(repository=repository)

    predictions = [
        (anomaly_prediction(), 0, 39),
        (anomaly_prediction(), 100, 139),
    ]

    incidents = service.process_batch(
        machine_id="machine-1-1",
        predictions=predictions,
    )

    assert len(incidents) == 2
    assert len(repository.list_all()) == 2


def test_mixed_predictions_only_save_anomalies(intake_service):
    predictions = [
        (normal_prediction(), 0, 39),
        (anomaly_prediction(), 10, 49),
        (normal_prediction(), 20, 59),
        (anomaly_prediction(), 30, 69),
    ]

    incidents = intake_service.process_batch(
        machine_id="machine-1-1",
        predictions=predictions,
    )

    assert len(incidents) == 1
    assert len(incidents[0].evidence) == 2


def test_detection_timestamp_is_preserved(intake_service):
    timestamp = datetime(
        2026, 12, 25, 10, 30, tzinfo=timezone.utc
    )

    predictions = [
        (anomaly_prediction(), 0, 39),
    ]

    incidents = intake_service.process_batch(
        machine_id="machine-1-1",
        predictions=predictions,
        detected_at=timestamp,
    )

    assert incidents[0].first_seen == timestamp
    assert incidents[0].last_seen == timestamp
    assert incidents[0].evidence[0].detected_at == timestamp


def test_different_batches_are_not_merged(intake_service):
    first_batch = [
        (anomaly_prediction(), 0, 39),
    ]

    second_batch = [
        (anomaly_prediction(), 0, 39),
    ]

    first_result = intake_service.process_batch(
        machine_id="machine-1-1",
        predictions=first_batch,
    )

    second_result = intake_service.process_batch(
        machine_id="machine-1-1",
        predictions=second_batch,
    )

    assert len(first_result) == 1
    assert len(second_result) == 1
    assert first_result[0].incident_id != second_result[0].incident_id

    assert len(intake_service.repository.list_all()) == 2


def test_empty_machine_id_is_rejected(intake_service):
    with pytest.raises(ValueError):
        intake_service.process_batch(
            machine_id=" ",
            predictions=[],
        )


def test_negative_max_gap_is_rejected(repository):
    with pytest.raises(ValueError):
        IncidentIntakeService(
            repository=repository,
            max_gap_rows=-1,
        )
