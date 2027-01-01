
from datetime import UTC, datetime

import httpx
import pytest

import app as main_app
import incident_copilot.api as incident_api
from incident_copilot.rca.schemas import (
    RCAConclusion,
    RCAReport,
    RootCauseHypothesis,
)
from incident_copilot.remediation.schemas import (
    RemediationPlan,
    RemediationPlanStatus,
)
from incident_copilot.schemas.incident import (
    AnomalyEvidence,
    Incident,
)
from incident_copilot.storage.database import initialize_database
from incident_copilot.storage.incident_repository import IncidentRepository

# ============================================================
# FIXTURES
# ============================================================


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
    now = datetime.now(UTC)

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

    assert len(calls) == 1
    assert calls[0]["sequence_count"] == 3
    assert calls[0]["threshold"] == 0.000350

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


# ============================================================
# INVESTIGATION API TEST HELPERS
# ============================================================


def make_telemetry_record():
    return {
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


def make_log_records():
    now = datetime.now(UTC).isoformat()

    return [
        {
            "timestamp": now,
            "level": "WARNING",
            "message": "CPU utilization is unusually high.",
        },
        {
            "timestamp": now,
            "level": "ERROR",
            "message": "Service response time exceeded the limit.",
        },
    ]


# ============================================================
# INVESTIGATION API TESTS
# ============================================================


@pytest.mark.anyio
async def test_investigate_incident_collects_all_evidence(
    client,
    repository,
    sample_incident,
):
    saved = repository.save(sample_incident)

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/investigate",
        json={
            "telemetry_records": [make_telemetry_record()],
            "log_records": make_log_records(),
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["incident_id"] == saved.incident_id
    assert result["investigation_status"] == "completed"
    assert result["investigation_plan"]

    assert result["anomaly_evidence_status"] == "completed"
    assert result["telemetry_evidence_status"] == "completed"
    assert result["log_evidence_status"] == "completed"

    sources = {
        item["source"]
        for item in result["collected_evidence"]
    }

    assert sources == {
        "anomaly_detection_model",
        "telemetry_records",
        "system_logs",
    }

    assert len(result["collected_evidence"]) == 3
    assert result["errors"] == []

    stored = repository.get_by_id(saved.incident_id)

    assert stored.status == saved.status


@pytest.mark.anyio
async def test_investigate_incident_without_optional_sources(
    client,
    repository,
    sample_incident,
):
    saved = repository.save(sample_incident)

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/investigate",
        json={},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["investigation_status"] == "completed"
    assert result["anomaly_evidence_status"] == "completed"
    assert result["telemetry_evidence_status"] == "unavailable"
    assert result["log_evidence_status"] == "unavailable"

    assert len(result["collected_evidence"]) == 1
    assert result["errors"] == []


@pytest.mark.anyio
async def test_investigate_nonexistent_incident_returns_404(client):
    response = await client.post(
        "/api/incidents/nonexistent-id/investigate",
        json={},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Incident not found"


# ============================================================
# ROOT CAUSE ANALYSIS API TEST HELPERS
# ============================================================


def make_rca_payload(
    incident_id,
    investigation_status="completed",
    telemetry_status="completed",
    log_status="completed",
):
    return {
        "investigation": {
            "incident_id": incident_id,
            "incident_context": {
                "machine_id": "machine-1",
                "title": "Anomaly detected on machine-1",
                "description": "Test anomaly incident",
            },
            "investigation_plan": [
                "Inspect anomaly evidence",
                "Correlate telemetry and logs",
            ],
            "collected_evidence": [
                {
                    "source": "anomaly_detection_model",
                    "evidence_count": 1,
                    "evidence": [
                        {
                            "mse": 0.001,
                            "threshold": 0.000350,
                            "model_name": "lstm_autoencoder",
                            "sequence_length": 40,
                            "start_row": 0,
                            "end_row": 39,
                            "detected_at": datetime.now(
                                UTC
                            ).isoformat(),
                            "exceeded_threshold": True,
                        }
                    ],
                }
            ],
            "anomaly_evidence_status": "completed",
            "telemetry_evidence_status": telemetry_status,
            "log_evidence_status": log_status,
            "investigation_status": investigation_status,
            "errors": [],
        },
        "telemetry_records": [],
        "telemetry_thresholds": {},
        "log_records": [],
        "log_start_time": None,
        "log_end_time": None,
    }


def make_mock_rca_report(incident_id):
    hypothesis = RootCauseHypothesis(
        title="Insufficient evidence to determine root cause",
        explanation=(
            "The available anomaly evidence confirms unusual "
            "model reconstruction error, but does not establish "
            "the underlying cause."
        ),
        supporting_evidence=[],
        contradicting_evidence=[],
        missing_evidence=[
            "Additional telemetry and system logs are required."
        ],
        confidence_estimate=0.2,
        confidence_level="low",
    )

    return RCAReport(
        incident_id=incident_id,
        conclusion=RCAConclusion.INSUFFICIENT_EVIDENCE,
        summary=(
            "The available evidence is insufficient to determine "
            "a reliable root cause."
        ),
        hypotheses=[hypothesis],
        limitations=[
            "Insufficient supporting evidence."
        ],
    )


class MockRCAWorkflow:
    def __init__(
        self,
        result=None,
        error=None,
        captured_state=None,
    ):
        self.result = result
        self.error = error
        self.captured_state = captured_state

    def invoke(self, state):
        if self.captured_state is not None:
            self.captured_state.update(state)

        if self.error is not None:
            raise self.error

        return {
            **state,
            **self.result,
        }


# ============================================================
# ROOT CAUSE ANALYSIS API TESTS
# ============================================================


@pytest.mark.anyio
async def test_rca_endpoint_completes_successfully(
    client,
    repository,
    sample_incident,
    monkeypatch,
):
    saved = repository.save(sample_incident)

    report = make_mock_rca_report(saved.incident_id)

    monkeypatch.setattr(
        incident_api,
        "create_rca_workflow",
        lambda: MockRCAWorkflow(
            result={
                "rca_status": "inconclusive",
                "rca_report": report,
                "errors": [],
            }
        ),
    )

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/rca",
        json=make_rca_payload(saved.incident_id),
    )

    assert response.status_code == 200

    result = response.json()

    assert result["incident_id"] == saved.incident_id
    assert result["rca_status"] == "inconclusive"
    assert result["report"]["conclusion"] == "insufficient_evidence"
    assert result["report"]["hypotheses"]
    assert result["errors"] == []


@pytest.mark.anyio
async def test_rca_nonexistent_incident_returns_404(client):
    response = await client.post(
        "/api/incidents/nonexistent-id/rca",
        json=make_rca_payload("nonexistent-id"),
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Incident not found"


@pytest.mark.anyio
async def test_rca_rejects_incomplete_investigation(
    client,
    repository,
    sample_incident,
    monkeypatch,
):
    saved = repository.save(sample_incident)

    def workflow_must_not_run():
        pytest.fail(
            "RCA workflow must not run for incomplete investigation"
        )

    monkeypatch.setattr(
        incident_api,
        "create_rca_workflow",
        workflow_must_not_run,
    )

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/rca",
        json=make_rca_payload(
            saved.incident_id,
            investigation_status="in_progress",
        ),
    )

    assert response.status_code == 409
    assert "requires a completed investigation" in (
        response.json()["detail"]
    )


@pytest.mark.anyio
async def test_rca_rejects_investigation_for_another_incident(
    client,
    repository,
    sample_incident,
):
    saved = repository.save(sample_incident)

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/rca",
        json=make_rca_payload("another-incident-id"),
    )

    assert response.status_code == 422
    assert "does not match" in response.json()["detail"]


@pytest.mark.anyio
async def test_rca_preserves_unavailable_source_limitations(
    client,
    repository,
    sample_incident,
    monkeypatch,
):
    saved = repository.save(sample_incident)

    captured_state = {}

    report = make_mock_rca_report(saved.incident_id)

    monkeypatch.setattr(
        incident_api,
        "create_rca_workflow",
        lambda: MockRCAWorkflow(
            result={
                "rca_status": "inconclusive",
                "rca_report": report,
                "errors": [],
            },
            captured_state=captured_state,
        ),
    )

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/rca",
        json=make_rca_payload(
            saved.incident_id,
            telemetry_status="unavailable",
            log_status="unavailable",
        ),
    )

    assert response.status_code == 200

    assert captured_state["telemetry_evidence_status"] == "unavailable"
    assert captured_state["log_evidence_status"] == "unavailable"

    assert any(
        "Telemetry evidence status: unavailable" in item
        for item in captured_state["limitations"]
    )

    assert any(
        "System logs evidence status: unavailable" in item
        for item in captured_state["limitations"]
    )


@pytest.mark.anyio
async def test_rca_passes_original_source_records_to_workflow(
    client,
    repository,
    sample_incident,
    monkeypatch,
):
    saved = repository.save(sample_incident)

    captured_state = {}
    report = make_mock_rca_report(saved.incident_id)

    telemetry = [make_telemetry_record()]
    logs = make_log_records()
    thresholds = {"cpu_r": 0.7}

    payload = make_rca_payload(saved.incident_id)
    payload["telemetry_records"] = telemetry
    payload["telemetry_thresholds"] = thresholds
    payload["log_records"] = logs

    monkeypatch.setattr(
        incident_api,
        "create_rca_workflow",
        lambda: MockRCAWorkflow(
            result={
                "rca_status": "inconclusive",
                "rca_report": report,
                "errors": [],
            },
            captured_state=captured_state,
        ),
    )

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/rca",
        json=payload,
    )

    assert response.status_code == 200

    assert captured_state["telemetry_records"] == telemetry
    assert captured_state["telemetry_thresholds"] == thresholds
    assert captured_state["log_records"] == logs


@pytest.mark.anyio
async def test_rca_returns_500_when_workflow_raises(
    client,
    repository,
    sample_incident,
    monkeypatch,
):
    saved = repository.save(sample_incident)

    monkeypatch.setattr(
        incident_api,
        "create_rca_workflow",
        lambda: MockRCAWorkflow(
            error=RuntimeError("Mock RCA workflow failure")
        ),
    )

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/rca",
        json=make_rca_payload(saved.incident_id),
    )

    assert response.status_code == 500
    assert "RCA workflow execution failed" in response.json()["detail"]


@pytest.mark.anyio
async def test_rca_returns_500_when_workflow_reports_failure(
    client,
    repository,
    sample_incident,
    monkeypatch,
):
    saved = repository.save(sample_incident)

    monkeypatch.setattr(
        incident_api,
        "create_rca_workflow",
        lambda: MockRCAWorkflow(
            result={
                "rca_status": "failed",
                "rca_report": None,
                "errors": ["Mock reasoning failure"],
            }
        ),
    )

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/rca",
        json=make_rca_payload(saved.incident_id),
    )

    assert response.status_code == 500
    assert response.json()["detail"]["message"] == (
        "Root cause analysis failed"
    )
    assert "Mock reasoning failure" in (
        response.json()["detail"]["errors"]
    )


# ============================================================
# REMEDIATION API TEST HELPERS
# ============================================================


def make_remediation_payload(incident_id):
    return {
        "rca_report": make_mock_rca_report(incident_id).model_dump(
            mode="json"
        )
    }


def make_diagnostic_remediation_plan(incident_id):
    return RemediationPlan(
        incident_id=incident_id,
        rca_conclusion=RCAConclusion.INSUFFICIENT_EVIDENCE,
        status=RemediationPlanStatus.DIAGNOSTIC_ONLY,
        recommendations=[],
        limitations=[
            "Insufficient supporting evidence for corrective actions."
        ],
    )


# ============================================================
# REMEDIATION API TESTS
# ============================================================


@pytest.mark.anyio
async def test_remediation_endpoint_completes_successfully(
    client,
    repository,
    sample_incident,
    monkeypatch,
):
    saved = repository.save(sample_incident)

    plan = make_diagnostic_remediation_plan(saved.incident_id)
    captured_state = {}

    workflow = MockRCAWorkflow(
        result={
            "remediation_status": "completed",
            "remediation_plan": plan,
            "errors": [],
        },
        captured_state=captured_state,
    )

    monkeypatch.setattr(
        incident_api,
        "create_remediation_workflow",
        lambda: workflow,
    )

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/remediation",
        json=make_remediation_payload(saved.incident_id),
    )

    assert response.status_code == 200

    result = response.json()

    assert result["incident_id"] == saved.incident_id
    assert result["remediation_status"] == "completed"
    assert result["plan"]["status"] == "diagnostic_only"
    assert result["errors"] == []

    assert captured_state["incident_id"] == saved.incident_id
    assert (
        captured_state["incident_context"]["severity"]
        == saved.severity.value
    )


@pytest.mark.anyio
async def test_remediation_nonexistent_incident_returns_404(client):
    response = await client.post(
        "/api/incidents/nonexistent-id/remediation",
        json=make_remediation_payload("nonexistent-id"),
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Incident not found"


@pytest.mark.anyio
async def test_remediation_rejects_mismatched_rca_incident_id(
    client,
    repository,
    sample_incident,
):
    saved = repository.save(sample_incident)

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/remediation",
        json=make_remediation_payload("different-incident-id"),
    )

    assert response.status_code == 422
    assert "does not match" in response.json()["detail"]


@pytest.mark.anyio
async def test_remediation_rejects_invalid_rca_report(
    client,
    repository,
    sample_incident,
):
    saved = repository.save(sample_incident)

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/remediation",
        json={
            "rca_report": {
                "incident_id": saved.incident_id,
            }
        },
    )

    assert response.status_code == 422


@pytest.mark.anyio
async def test_remediation_returns_blocked_plan(
    client,
    repository,
    sample_incident,
    monkeypatch,
):
    saved = repository.save(sample_incident)

    plan = RemediationPlan(
        incident_id=saved.incident_id,
        rca_conclusion=RCAConclusion.INSUFFICIENT_EVIDENCE,
        status=RemediationPlanStatus.BLOCKED,
        recommendations=[],
        limitations=[
            "Remediation could not be generated."
        ],
    )

    workflow = MockRCAWorkflow(
        result={
            "remediation_status": "failed",
            "remediation_plan": plan,
            "errors": ["Recommendation validation failed."],
        },
    )

    monkeypatch.setattr(
        incident_api,
        "create_remediation_workflow",
        lambda: workflow,
    )

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/remediation",
        json=make_remediation_payload(saved.incident_id),
    )

    assert response.status_code == 200

    result = response.json()

    assert result["plan"]["status"] == "blocked"
    assert result["remediation_status"] == "failed"
    assert result["errors"]


@pytest.mark.anyio
async def test_remediation_returns_500_when_workflow_raises(
    client,
    repository,
    sample_incident,
    monkeypatch,
):
    saved = repository.save(sample_incident)

    class FailingWorkflow:
        def invoke(self, state):
            raise RuntimeError("Simulated workflow failure")

    monkeypatch.setattr(
        incident_api,
        "create_remediation_workflow",
        lambda: FailingWorkflow(),
    )

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/remediation",
        json=make_remediation_payload(saved.incident_id),
    )

    assert response.status_code == 500
    assert (
        "Remediation workflow execution failed"
        in response.json()["detail"]
    )


@pytest.mark.anyio
async def test_remediation_does_not_change_incident_status(
    client,
    repository,
    sample_incident,
    monkeypatch,
):
    saved = repository.save(sample_incident)
    original_status = saved.status

    plan = make_diagnostic_remediation_plan(saved.incident_id)

    workflow = MockRCAWorkflow(
        result={
            "remediation_status": "completed",
            "remediation_plan": plan,
            "errors": [],
        },
    )

    monkeypatch.setattr(
        incident_api,
        "create_remediation_workflow",
        lambda: workflow,
    )

    response = await client.post(
        f"/api/incidents/{saved.incident_id}/remediation",
        json=make_remediation_payload(saved.incident_id),
    )

    assert response.status_code == 200

    updated_incident = repository.get_by_id(saved.incident_id)

    assert updated_incident.status == original_status
