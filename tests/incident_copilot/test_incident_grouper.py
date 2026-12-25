
from datetime import datetime, timedelta, timezone

import pytest

from incident_copilot.ingestion.event_normalizer import normalize_prediction
from incident_copilot.ingestion.incident_grouper import group_overlapping_incidents
from incident_copilot.ingestion.prediction_client import PredictionResult


BASE_TIME = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)


def make_incident(machine_id: str, start: int, end: int, minute: int = 0):
    result = PredictionResult(
        mse=0.0008,
        threshold=0.00035,
        prediction="Anomaly",
        is_anomaly=True,
    )

    return normalize_prediction(
        result=result,
        machine_id=machine_id,
        start_row=start,
        end_row=end,
        detected_at=BASE_TIME + timedelta(minutes=minute),
    )


def test_overlapping_windows_are_merged():
    incidents = [
        make_incident("machine-1", 0, 39),
        make_incident("machine-1", 10, 49, 1),
        make_incident("machine-1", 20, 59, 2),
    ]

    grouped = group_overlapping_incidents(incidents)

    assert len(grouped) == 1
    assert len(grouped[0].evidence) == 3
    assert [e.start_row for e in grouped[0].evidence] == [0, 10, 20]


def test_non_overlapping_windows_remain_separate():
    incidents = [
        make_incident("machine-1", 0, 39),
        make_incident("machine-1", 50, 89),
    ]

    grouped = group_overlapping_incidents(incidents)

    assert len(grouped) == 2


def test_different_machines_are_never_merged():
    incidents = [
        make_incident("machine-1", 0, 39),
        make_incident("machine-2", 10, 49),
    ]

    grouped = group_overlapping_incidents(incidents)

    assert len(grouped) == 2
    assert {incident.machine_id for incident in grouped} == {
        "machine-1",
        "machine-2",
    }


def test_group_preserves_all_evidence_and_timeline():
    incidents = [
        make_incident("machine-1", 0, 39, 0),
        make_incident("machine-1", 10, 49, 2),
    ]

    grouped = group_overlapping_incidents(incidents)
    merged = grouped[0]

    assert len(merged.evidence) == 2
    assert merged.first_seen == BASE_TIME
    assert merged.last_seen == BASE_TIME + timedelta(minutes=2)
    assert merged.incident_id == incidents[0].incident_id


def test_max_gap_rows_can_merge_nearby_windows():
    incidents = [
        make_incident("machine-1", 0, 39),
        make_incident("machine-1", 45, 84),
    ]

    grouped = group_overlapping_incidents(incidents, max_gap_rows=5)

    assert len(grouped) == 1
    assert len(grouped[0].evidence) == 2


def test_negative_max_gap_is_rejected():
    with pytest.raises(ValueError, match="max_gap_rows cannot be negative"):
        group_overlapping_incidents([], max_gap_rows=-1)


def test_grouping_does_not_mutate_input_incidents():
    incidents = [
        make_incident("machine-1", 0, 39),
        make_incident("machine-1", 10, 49),
    ]
    original_ids = [incident.incident_id for incident in incidents]
    original_evidence_counts = [len(incident.evidence) for incident in incidents]

    group_overlapping_incidents(incidents)

    assert [incident.incident_id for incident in incidents] == original_ids
    assert [len(incident.evidence) for incident in incidents] == original_evidence_counts
