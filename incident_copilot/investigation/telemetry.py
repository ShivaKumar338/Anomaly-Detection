
import math
from typing import Any


TELEMETRY_FEATURES = [
    "cpu_r",
    "load_1",
    "load_5",
    "mem_u",
    "disk_q",
    "disk_r",
    "disk_w",
    "disk_u",
    "eth1_fi",
    "eth1_fo",
    "tcp_timeouts",
]


def inspect_telemetry(
    records: list[dict[str, Any]],
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Inspect structured server telemetry records.

    Thresholds are optional and must be explicitly supplied.
    No automatic root-cause inference is performed.
    """

    if not records:
        raise ValueError("Telemetry records cannot be empty")

    thresholds = thresholds or {}

    invalid_thresholds = set(thresholds) - set(TELEMETRY_FEATURES)

    if invalid_thresholds:
        raise ValueError(
            f"Unknown telemetry threshold features: "
            f"{sorted(invalid_thresholds)}"
        )

    validated_records = []

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(
                f"Telemetry record {index} must be a dictionary"
            )

        missing_features = [
            feature
            for feature in TELEMETRY_FEATURES
            if feature not in record
        ]

        if missing_features:
            raise ValueError(
                f"Telemetry record {index} is missing features: "
                f"{missing_features}"
            )

        validated_record = {}

        for feature in TELEMETRY_FEATURES:
            try:
                value = float(record[feature])
            except (TypeError, ValueError):
                raise ValueError(
                    f"Invalid numeric value for '{feature}' "
                    f"in telemetry record {index}"
                )

            if not math.isfinite(value):
                raise ValueError(
                    f"Non-finite value for '{feature}' "
                    f"in telemetry record {index}"
                )

            validated_record[feature] = value

        if "timestamp" in record:
            validated_record["timestamp"] = record["timestamp"]

        validated_records.append(validated_record)

    validated_thresholds = {}

    for feature, threshold in thresholds.items():
        try:
            value = float(threshold)
        except (TypeError, ValueError):
            raise ValueError(
                f"Threshold for '{feature}' must be numeric"
            )

        if not math.isfinite(value):
            raise ValueError(
                f"Threshold for '{feature}' must be finite"
            )

        validated_thresholds[feature] = value

    statistics = {}

    for feature in TELEMETRY_FEATURES:
        values = [
            record[feature]
            for record in validated_records
        ]

        metric_result = {
            "minimum": min(values),
            "maximum": max(values),
            "average": math.fsum(values) / len(values),
        }

        if feature in validated_thresholds:
            threshold = validated_thresholds[feature]

            exceedances = [
                value
                for value in values
                if value > threshold
            ]

            metric_result["threshold"] = threshold
            metric_result["exceedance_count"] = len(exceedances)
            metric_result["threshold_exceeded"] = bool(exceedances)

        statistics[feature] = metric_result

    return {
        "source": "telemetry_records",
        "collection_status": "completed",
        "record_count": len(validated_records),
        "features_inspected": TELEMETRY_FEATURES,
        "statistics": statistics,
        "thresholds_configured": validated_thresholds,
    }
