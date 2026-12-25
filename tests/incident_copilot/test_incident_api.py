
from datetime import datetime, timezone

import httpx
import pytest

import app as main_app
import incident_copilot.api as incident_api

from incident_copilot.schemas.incident import (
    AnomalyEvidence,
    Incident,
)
from incident_copilot.storage.database import initialize_database
from incident_copilot.storage.incident_repository import IncidentRepository


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def repository(tmp_path, monkeypatch):
    test_database_path = tmp_path / "test_incidents.db"

    initialize_database(test_database_path)

    test_repository = IncidentRepository(
        database_path=test_database_path
    )

    monkeypatch.setattr(
        incident_api,
        "repository",
        test_repository,
    )

    monkeypatch.setattr(
        main_app,
        "initialize_database",
        lambda: None,
    )

    return test_repository


@pytest.fixture
def sample_incident():
    now = datetime.now(timezone.utc)

    evidence = AnomalyEvidence(
        mse=0.001,
        threshold=0.000350,
        start_row=0,
        end_row=39,
        detected_at=now,
    )

    return Incident(
        machine_id="machine-1",
        title="Anomaly detected on machine-1",
        description="Test anomaly incident",
        evidence=[evidence],
        first_seen=now,
        last_seen=now,
    )


@pytest.fixture
async def client(repository):
    transport = httpx.ASGITransport(
        app=main_app.app
    )

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as test_client:
        yield test_client


# ============================================================
# EXISTING INCIDENT ENDPOINT TESTS
# ============================================================

@pytest.mark.anyio
async def test_list_incidents_empty(client):
    response = await client.get("/api/incidents/")

    assert response.status_code == 200
    assert response.json() == []


@pytest.mark.anyio
async def test_get_existing_incident(
    client,
    repository,
    sample_incident,
):
    saved = repository.save(sample_incident)

    response = await client.get(
        f"/api/incidents/{saved.incident_id}"
    )

    assert response.status_code == 200
    assert response.json()["incident_id"] == saved.incident_id
    assert response.json()["machine_id"] == "machine-1"


@pytest.mark.anyio
async def test_get_nonexistent_incident_returns_404(client):
    response = await client.get(
        "/api/incidents/nonexistent-id"
    )

    assert response.status_code == 404


@pytest.mark.anyio
async def test_update_incident_status(
    client,
    repository,
    sample_incident,
):
    saved = repository.save(sample_incident)

    response = await client.patch(
        f"/api/incidents/{saved.incident_id}/status",
        json={"new_status": "investigating"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "investigating"


@pytest.mark.anyio
async def test_update_nonexistent_incident_returns_404(client):
    response = await client.patch(
        "/api/incidents/nonexistent-id/status",
        json={"new_status": "investigating"},
    )

    assert response.status_code == 404


@pytest.mark.anyio
async def test_invalid_status_returns_422(
    client,
    repository,
    sample_incident,
):
    saved = repository.save(sample_incident)

    response = await client.patch(
        f"/api/incidents/{saved.incident_id}/status",
        json={"new_status": "invalid-status"},
    )

    assert response.status_code == 422


@pytest.mark.anyio
async def test_filter_incidents_by_machine(
    client,
    repository,
    sample_incident,
):
    repository.save(sample_incident)

    response = await client.get(
        "/api/incidents/",
        params={"machine_id": "machine-1"},
    )

    assert response.status_code == 200
    assert len(response.json()) == 1

    response = await client.get(
        "/api/incidents/",
        params={"machine_id": "machine-2"},
    )

    assert response.status_code == 200
    assert response.json() == []


# ============================================================
# BATCH PREDICTION TEST HELPERS
# ============================================================

def make_ingestion_window(start_row):
    return {
        "start_row": start_row,
        "end_row": start_row + 39,
        "sequence": [[0.1] * 11 for _ in range(40)],
    }


def anomaly_result(threshold=0.000350):
    return {
        "mse": 0.001,
        "threshold": threshold,
        "prediction": "Anomaly",
        "is_anomaly": True,
    }


def normal_result(threshold=0.000350):
    return {
        "mse": 0.0001,
        "threshold": threshold,
        "prediction": "Normal",
        "is_anomaly": False,
    }


def mock_prediction_function(results):
    """
    Create a mock matching the batch prediction interface.

    The function receives all sequences together and returns
    one prediction dictionary for each sequence.
    """
    def predict(sequences, threshold):
        return [
            {
                **result,
                "threshold": threshold,
            }
            for result in results
        ]

    return predict


# ============================================================
# INCIDENT INGESTION TESTS
# ============================================================

@pytest.mark.anyio
async def test_ingest_normal_predictions_create_no_incidents(
    client,
    repository,
    monkeypatch,
):
    monkeypatch.setattr(
        incident_api,
        "_prediction_function",
        mock_prediction_function([normal_result()]),
    )

    response = await client.post(
        "/api/incidents/ingest",
        json={
            "machine_id": "machine-1",
            "windows": [make_ingestion_window(0)],
        },
    )

    assert response.status_code == 200
    assert response.json() == []
    assert repository.list_all() == []


@pytest.mark.anyio
async def test_ingest_anomaly_creates_and_persists_incident(
    client,
    repository,
    monkeypatch,
):
    monkeypatch.setattr(
        incident_api,
        "_prediction_function",
        mock_prediction_function([anomaly_result()]),
    )

    response = await client.post(
        "/api/incidents/ingest",
        json={
            "machine_id": "machine-1",
            "windows": [make_ingestion_window(0)],
        },
    )

    assert response.status_code == 200

    created = response.json()

    assert len(created) == 1
    assert created[0]["machine_id"] == "machine-1"
    assert created[0]["evidence"][0]["mse"] == 0.001
    assert created[0]["evidence"][0]["threshold"] == 0.000350

    stored = repository.list_all()

    assert len(stored) == 1
    assert stored[0].incident_id == created[0]["incident_id"]


@pytest.mark.anyio
async def test_ingest_overlapping_anomalies_are_grouped(
    client,
    repository,
    monkeypatch,
):
    monkeypatch.setattr(
        incident_api,
        "_prediction_function",
        mock_prediction_function(
            [
                anomaly_result(),
                anomaly_result(),
            ]
        ),
    )

    response = await client.post(
        "/api/incidents/ingest",
        json={
            "machine_id": "machine-1",
            "windows": [
                make_ingestion_window(0),
                make_ingestion_window(10),
            ],
        },
    )

    assert response.status_code == 200

    created = response.json()

    assert len(created) == 1
    assert len(created[0]["evidence"]) == 2

    assert created[0]["evidence"][0]["start_row"] == 0
    assert created[0]["evidence"][1]["start_row"] == 10

    assert len(repository.list_all()) == 1


@pytest.mark.anyio
async def test_ingest_uses_batch_prediction(
    client,
    repository,
    monkeypatch,
):
    calls = []

    def mock_batch_predict(sequences, threshold):
        calls.append({
            "sequence_count": len(sequences),
            "threshold": threshold,
        })

        return [
            anomaly_result(threshold),
            normal_result(threshold),
            anomaly_result(threshold),
        ]

    monkeypatch.setattr(
        incident_api,
        "_prediction_function",
        mock_batch_predict,
    )

    response = await client.post(
        "/api/incidents/ingest",
        json={
            "machine_id": "machine-1",
            "windows": [
                make_ingestion_window(0),
                make_ingestion_window(10),
                make_ingestion_window(20),
            ],
        },
    )

    assert response.status_code == 200

    # All three windows must be processed in one model call.
    assert len(calls) == 1
    assert calls[0]["sequence_count"] == 3
    assert calls[0]["threshold"] == 0.000350

    # The two anomaly windows overlap and become one incident.
    assert len(response.json()) == 1
    assert len(response.json()[0]["evidence"]) == 2

    assert len(repository.list_all()) == 1


@pytest.mark.anyio
async def test_ingest_respects_custom_threshold(
    client,
    repository,
    monkeypatch,
):
    calls = []

    def mock_batch_predict(sequences, threshold):
        calls.append(threshold)

        return [{
            "mse": threshold + 0.001,
            "threshold": threshold,
            "prediction": "Anomaly",
            "is_anomaly": True,
        }]

    monkeypatch.setattr(
        incident_api,
        "_prediction_function",
        mock_batch_predict,
    )

    response = await client.post(
        "/api/incidents/ingest",
        json={
            "machine_id": "machine-1",
            "threshold": 0.005,
            "windows": [make_ingestion_window(0)],
        },
    )

    assert response.status_code == 200
    assert calls == [0.005]

    evidence = response.json()[0]["evidence"][0]

    assert evidence["threshold"] == 0.005
    assert evidence["mse"] == 0.006


@pytest.mark.anyio
async def test_ingest_rejects_invalid_sequence_shape(client):
    invalid_window = make_ingestion_window(0)

    invalid_window["sequence"] = [
        [0.1] * 11 for _ in range(39)
    ]

    response = await client.post(
        "/api/incidents/ingest",
        json={
            "machine_id": "machine-1",
            "windows": [invalid_window],
        },
    )

    assert response.status_code == 422


@pytest.mark.anyio
async def test_ingest_rejects_invalid_feature_count(client):
    invalid_window = make_ingestion_window(0)
    invalid_window["sequence"][0] = [0.1] * 10

    response = await client.post(
        "/api/incidents/ingest",
        json={
            "machine_id": "machine-1",
            "windows": [invalid_window],
        },
    )

    assert response.status_code == 422


@pytest.mark.anyio
async def test_ingest_returns_503_when_prediction_function_missing(
    client,
    repository,
    monkeypatch,
):
    monkeypatch.setattr(
        incident_api,
        "_prediction_function",
        None,
    )

    response = await client.post(
        "/api/incidents/ingest",
        json={
            "machine_id": "machine-1",
            "windows": [make_ingestion_window(0)],
        },
    )

    assert response.status_code == 503
    assert repository.list_all() == []


@pytest.mark.anyio
async def test_ingest_returns_500_when_prediction_fails(
    client,
    repository,
    monkeypatch,
):
    def failing_prediction_function(sequences, threshold):
        raise ValueError("Model inference failed")

    monkeypatch.setattr(
        incident_api,
        "_prediction_function",
        failing_prediction_function,
    )

    response = await client.post(
        "/api/incidents/ingest",
        json={
            "machine_id": "machine-1",
            "windows": [make_ingestion_window(0)],
        },
    )

    assert response.status_code == 500
    assert "ML prediction processing failed" in response.json()["detail"]
    assert repository.list_all() == []
