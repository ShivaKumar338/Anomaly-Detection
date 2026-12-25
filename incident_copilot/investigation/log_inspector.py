
from collections import Counter
from datetime import datetime
from typing import Any


VALID_LOG_LEVELS = {
    "DEBUG",
    "INFO",
    "WARNING",
    "ERROR",
    "CRITICAL",
}


def inspect_logs(
    records: list[dict[str, Any]],
    start_time: datetime | None = None,
    end_time: datetime | None = None,
) -> dict[str, Any]:
    """
    Validate, filter, and summarize structured system logs.

    Timestamps must be timezone-aware.
    This tool collects log evidence without inferring root causes.
    """

    if not records:
        raise ValueError("Log records cannot be empty")

    if start_time is not None:
        if start_time.tzinfo is None or start_time.utcoffset() is None:
            raise ValueError("start_time must be timezone-aware")

    if end_time is not None:
        if end_time.tzinfo is None or end_time.utcoffset() is None:
            raise ValueError("end_time must be timezone-aware")

    if start_time and end_time and start_time > end_time:
        raise ValueError("start_time cannot be after end_time")

    validated_records = []

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(
                f"Log record {index} must be a dictionary"
            )

        required_fields = {"timestamp", "level", "message"}
        missing_fields = required_fields - record.keys()

        if missing_fields:
            raise ValueError(
                f"Log record {index} is missing fields: "
                f"{sorted(missing_fields)}"
            )

        timestamp = record["timestamp"]

        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(
                    timestamp.replace("Z", "+00:00")
                )
            except ValueError:
                raise ValueError(
                    f"Invalid timestamp in log record {index}"
                )

        if not isinstance(timestamp, datetime):
            raise ValueError(
                f"Timestamp in log record {index} must be a datetime "
                "or ISO 8601 string"
            )

        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError(
                f"Timestamp in log record {index} must be timezone-aware"
            )

        level = record["level"]

        if not isinstance(level, str):
            raise ValueError(
                f"Log level in record {index} must be a string"
            )

        level = level.upper()

        if level not in VALID_LOG_LEVELS:
            raise ValueError(
                f"Unsupported log level '{level}' in record {index}"
            )

        message = record["message"]

        if not isinstance(message, str) or not message.strip():
            raise ValueError(
                f"Log message in record {index} must be non-empty"
            )

        validated_records.append(
            {
                "timestamp": timestamp,
                "level": level,
                "message": message.strip(),
            }
        )

    filtered_records = [
        record
        for record in validated_records
        if (
            (start_time is None or record["timestamp"] >= start_time)
            and
            (end_time is None or record["timestamp"] <= end_time)
        )
    ]

    level_counts = Counter(
        record["level"]
        for record in filtered_records
    )

    error_records = [
        record
        for record in filtered_records
        if record["level"] in {"ERROR", "CRITICAL"}
    ]

    warning_records = [
        record
        for record in filtered_records
        if record["level"] == "WARNING"
    ]

    message_counts = Counter(
        record["message"]
        for record in error_records
    )

    recurring_errors = [
        {
            "message": message,
            "count": count,
        }
        for message, count in message_counts.items()
        if count > 1
    ]

    return {
        "source": "system_logs",
        "collection_status": "completed",
        "total_records_received": len(records),
        "records_after_filtering": len(filtered_records),
        "time_window": {
            "start_time": (
                start_time.isoformat() if start_time else None
            ),
            "end_time": (
                end_time.isoformat() if end_time else None
            ),
        },
        "level_counts": dict(level_counts),
        "error_count": len(error_records),
        "warning_count": len(warning_records),
        "error_logs": [
            {
                **record,
                "timestamp": record["timestamp"].isoformat(),
            }
            for record in error_records
        ],
        "warning_logs": [
            {
                **record,
                "timestamp": record["timestamp"].isoformat(),
            }
            for record in warning_records
        ],
        "recurring_errors": recurring_errors,
    }
