
import pytest

from incident_copilot.investigation.telemetry import (
    TELEMETRY_FEATURES,
    inspect_telemetry,
)


@pytest.fixture
def telemetry_records():
    return [
        {
            feature: 0.1
            for feature in TELEMETRY_FEATURES
        },
        {
            feature: 0.3
            for feature in TELEMETRY_FEATURES
        },
        {
            feature: 0.5
            for feature in TELEMETRY_FEATURES
        },
    ]


def test_inspects_all_telemetry_features(telemetry_records):
    result = inspect_telemetry(telemetry_records)

    assert result["collection_status"] == "completed"
    assert result["record_count"] == 3
    assert len(result["features_inspected"]) == 11


def test_calculates_metric_statistics(telemetry_records):
    result = inspect_telemetry(telemetry_records)

    cpu = result["statistics"]["cpu_r"]

    assert cpu["minimum"] == pytest.approx(0.1)
    assert cpu["maximum"] == pytest.approx(0.5)
    assert cpu["average"] == pytest.approx(0.3)


def test_detects_threshold_exceedances(telemetry_records):
    result = inspect_telemetry(
        telemetry_records,
        thresholds={"cpu_r": 0.3},
    )

    cpu = result["statistics"]["cpu_r"]

    assert cpu["threshold"] == 0.3
    assert cpu["exceedance_count"] == 1
    assert cpu["threshold_exceeded"] is True


def test_does_not_flag_without_threshold(telemetry_records):
    result = inspect_telemetry(telemetry_records)

    cpu = result["statistics"]["cpu_r"]

    assert "threshold_exceeded" not in cpu


def test_rejects_empty_records():
    with pytest.raises(ValueError, match="cannot be empty"):
        inspect_telemetry([])


def test_rejects_missing_features(telemetry_records):
    telemetry_records[0].pop("cpu_r")

    with pytest.raises(ValueError, match="missing features"):
        inspect_telemetry(telemetry_records)


def test_rejects_non_numeric_values(telemetry_records):
    telemetry_records[0]["cpu_r"] = "invalid"

    with pytest.raises(ValueError, match="Invalid numeric value"):
        inspect_telemetry(telemetry_records)


def test_rejects_non_finite_values(telemetry_records):
    telemetry_records[0]["cpu_r"] = float("nan")

    with pytest.raises(ValueError, match="Non-finite value"):
        inspect_telemetry(telemetry_records)


def test_rejects_unknown_threshold_features(telemetry_records):
    with pytest.raises(ValueError, match="Unknown telemetry threshold"):
        inspect_telemetry(
            telemetry_records,
            thresholds={"unknown_metric": 0.5},
        )


def test_rejects_non_finite_thresholds(telemetry_records):
    with pytest.raises(ValueError, match="must be finite"):
        inspect_telemetry(
            telemetry_records,
            thresholds={"cpu_r": float("inf")},
        )


def test_rejects_non_dictionary_records():
    with pytest.raises(ValueError, match="must be a dictionary"):
        inspect_telemetry(["invalid"])
