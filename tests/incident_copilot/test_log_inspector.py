
from datetime import datetime, timedelta, timezone

import pytest

from incident_copilot.investigation.log_inspector import inspect_logs


@pytest.fixture
def log_records():
    now = datetime.now(timezone.utc)

    return [
        {
            "timestamp": now.isoformat(),
            "level": "INFO",
            "message": "Application started",
        },
        {
            "timestamp": (now + timedelta(seconds=10)).isoformat(),
            "level": "WARNING",
            "message": "Memory usage increasing",
        },
        {
            "timestamp": (now + timedelta(seconds=20)).isoformat(),
            "level": "ERROR",
            "message": "Database connection failed",
        },
        {
            "timestamp": (now + timedelta(seconds=30)).isoformat(),
            "level": "ERROR",
            "message": "Database connection failed",
        },
        {
            "timestamp": (now + timedelta(seconds=40)).isoformat(),
            "level": "CRITICAL",
            "message": "Service unavailable",
        },
    ]


def test_inspects_log_records(log_records):
    result = inspect_logs(log_records)

    assert result["collection_status"] == "completed"
    assert result["total_records_received"] == 5
    assert result["records_after_filtering"] == 5


def test_counts_log_levels(log_records):
    result = inspect_logs(log_records)

    assert result["level_counts"]["INFO"] == 1
    assert result["level_counts"]["WARNING"] == 1
    assert result["level_counts"]["ERROR"] == 2
    assert result["level_counts"]["CRITICAL"] == 1


def test_extracts_error_logs(log_records):
    result = inspect_logs(log_records)

    assert result["error_count"] == 3
    assert len(result["error_logs"]) == 3


def test_extracts_warning_logs(log_records):
    result = inspect_logs(log_records)

    assert result["warning_count"] == 1
    assert result["warning_logs"][0]["message"] == (
        "Memory usage increasing"
    )


def test_identifies_recurring_errors(log_records):
    result = inspect_logs(log_records)

    assert result["recurring_errors"] == [
        {
            "message": "Database connection failed",
            "count": 2,
        }
    ]


def test_filters_logs_by_time_window(log_records):
    start = datetime.fromisoformat(
        log_records[1]["timestamp"]
    )
    end = datetime.fromisoformat(
        log_records[3]["timestamp"]
    )

    result = inspect_logs(
        log_records,
        start_time=start,
        end_time=end,
    )

    assert result["records_after_filtering"] == 3
    assert result["warning_count"] == 1
    assert result["error_count"] == 2


def test_rejects_empty_records():
    with pytest.raises(ValueError, match="cannot be empty"):
        inspect_logs([])


def test_rejects_missing_fields(log_records):
    log_records[0].pop("message")

    with pytest.raises(ValueError, match="missing fields"):
        inspect_logs(log_records)


def test_rejects_invalid_log_level(log_records):
    log_records[0]["level"] = "TRACE"

    with pytest.raises(ValueError, match="Unsupported log level"):
        inspect_logs(log_records)


def test_rejects_naive_timestamp(log_records):
    log_records[0]["timestamp"] = "2026-12-25T10:00:00"

    with pytest.raises(ValueError, match="timezone-aware"):
        inspect_logs(log_records)


def test_rejects_invalid_time_window(log_records):
    now = datetime.now(timezone.utc)

    with pytest.raises(ValueError, match="cannot be after"):
        inspect_logs(
            log_records,
            start_time=now + timedelta(hours=1),
            end_time=now,
        )


def test_rejects_naive_filter_timestamp(log_records):
    with pytest.raises(ValueError, match="start_time must be timezone-aware"):
        inspect_logs(
            log_records,
            start_time=datetime(2026, 12, 25, 10, 0),
        )
