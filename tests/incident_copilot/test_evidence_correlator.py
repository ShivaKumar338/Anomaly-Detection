
from datetime import datetime, timedelta, timezone

import pytest

from incident_copilot.investigation.telemetry import TELEMETRY_FEATURES
from incident_copilot.rca.evidence_correlator import correlate_evidence


@pytest.fixture
def base_time():
    return datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def collected_evidence(base_time):
    return [
        {
            "source": "anomaly_detection_model",
            "collection_status": "completed",
            "evidence": [
                {
                    "mse": 0.85,
                    "threshold": 0.50,
                    "detected_at": base_time.isoformat(),
                }
            ],
        }
    ]


@pytest.fixture
def telemetry_records(base_time):
    record = {feature: 0.1 for feature in TELEMETRY_FEATURES}
    record["cpu_r"] = 0.95
    record["tcp_timeouts"] = 15.0
    record["timestamp"] = (
        base_time + timedelta(seconds=30)
    ).isoformat()

    return [record]


@pytest.fixture
def telemetry_thresholds():
    return {
        "cpu_r": 0.80,
        "tcp_timeouts": 10.0,
    }


@pytest.fixture
def log_records(base_time):
    return [
        {
            "timestamp": (
                base_time + timedelta(seconds=45)
            ).isoformat(),
            "level": "ERROR",
            "message": "Service connection timeout",
        }
    ]


def test_extracts_all_evidence(
    collected_evidence,
    telemetry_records,
    telemetry_thresholds,
    log_records,
):
    result = correlate_evidence(
        collected_evidence,
        telemetry_records,
        telemetry_thresholds,
        log_records,
        correlation_window_seconds=60,
    )

    assert result["observation_count"] == 4
    assert result["correlation_count"] == 3
    assert result["causality_established"] is False


def test_detects_telemetry_threshold_exceedances(
    telemetry_records,
    telemetry_thresholds,
):
    result = correlate_evidence(
        [],
        telemetry_records,
        telemetry_thresholds,
    )

    assert result["observation_count"] == 2

    observations = result["observations"]

    assert all(
        item["source"] == "telemetry_records"
        for item in observations
    )

    assert any(
        "cpu_r" in item["observation"]
        for item in observations
    )
    assert any(
        "tcp_timeouts" in item["observation"]
        for item in observations
    )


def test_reports_missing_telemetry_timestamp(
    telemetry_records,
    telemetry_thresholds,
):
    telemetry_records[0].pop("timestamp")

    result = correlate_evidence(
        [],
        telemetry_records,
        telemetry_thresholds,
    )

    timestamp_limitations = [
        limitation
        for limitation in result["limitations"]
        if "telemetry records have" in limitation
    ]

    assert len(timestamp_limitations) == 1
    assert (
        timestamp_limitations[0]
        == "1 of 1 valid telemetry records have missing or invalid "
        "timezone-aware timestamps; temporal correlation with "
        "telemetry is unavailable."
    )


def test_reports_invalid_anomaly_timestamp(collected_evidence):
    collected_evidence[0]["evidence"][0]["detected_at"] = (
        "invalid-timestamp"
    )

    result = correlate_evidence(collected_evidence)

    assert any(
        "no valid timezone-aware detection timestamp" in limitation
        for limitation in result["limitations"]
    )


def test_does_not_correlate_without_configured_window(
    collected_evidence,
    telemetry_records,
    telemetry_thresholds,
    log_records,
):
    result = correlate_evidence(
        collected_evidence,
        telemetry_records,
        telemetry_thresholds,
        log_records,
    )

    assert result["correlation_count"] == 0
    assert result["correlations"] == []
    assert any(
        "no correlation window was configured" in limitation
        for limitation in result["limitations"]
    )


def test_correlates_only_evidence_within_window(
    collected_evidence,
    telemetry_records,
    telemetry_thresholds,
    log_records,
):
    result = correlate_evidence(
        collected_evidence,
        telemetry_records,
        telemetry_thresholds,
        log_records,
        correlation_window_seconds=40,
    )

    assert result["correlation_count"] == 2

    assert all(
        correlation["relationship"] == "temporal_proximity_only"
        for correlation in result["correlations"]
    )


def test_rejects_invalid_correlation_window():
    with pytest.raises(ValueError):
        correlate_evidence(
            [],
            correlation_window_seconds=0,
        )

    with pytest.raises(ValueError):
        correlate_evidence(
            [],
            correlation_window_seconds=-10,
        )

    with pytest.raises(ValueError):
        correlate_evidence(
            [],
            correlation_window_seconds=float("inf"),
        )


def test_rejects_unknown_telemetry_threshold():
    with pytest.raises(ValueError, match="Unknown telemetry threshold"):
        correlate_evidence(
            [],
            telemetry_thresholds={"unknown_feature": 0.5},
        )


def test_ignores_non_finite_telemetry_values(
    telemetry_records,
):
    telemetry_records[0]["cpu_r"] = float("nan")

    result = correlate_evidence(
        [],
        telemetry_records,
        {"cpu_r": 0.8},
    )

    assert result["observation_count"] == 0


def test_does_not_establish_causality(
    collected_evidence,
    telemetry_records,
    telemetry_thresholds,
    log_records,
):
    result = correlate_evidence(
        collected_evidence,
        telemetry_records,
        telemetry_thresholds,
        log_records,
        correlation_window_seconds=60,
    )

    assert result["causality_established"] is False
