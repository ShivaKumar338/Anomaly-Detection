
import math
from datetime import datetime
from typing import Any

from incident_copilot.rca.schemas import EvidenceReference
from incident_copilot.investigation.telemetry import TELEMETRY_FEATURES


def _parse_timestamp(value: Any) -> datetime | None:
    """Parse a timezone-aware datetime or ISO 8601 timestamp."""

    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None

    if not isinstance(value, datetime):
        return None

    if value.tzinfo is None or value.utcoffset() is None:
        return None

    return value


def _finite_number(value: Any) -> float | None:
    """Convert a value to a finite float, if possible."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if math.isfinite(number) else None


def correlate_evidence(
    collected_evidence: list[dict[str, Any]],
    telemetry_records: list[dict[str, Any]] | None = None,
    telemetry_thresholds: dict[str, float] | None = None,
    log_records: list[dict[str, Any]] | None = None,
    correlation_window_seconds: float | None = None,
) -> dict[str, Any]:
    """
    Extract evidence observations and identify temporal proximity.

    Temporal proximity is not proof of causation.

    When no correlation window is supplied, observations are extracted
    without asserting temporal relationships.
    """

    if correlation_window_seconds is not None:
        if (
            not math.isfinite(correlation_window_seconds)
            or correlation_window_seconds <= 0
        ):
            raise ValueError(
                "correlation_window_seconds must be a positive finite number"
            )

    telemetry_records = telemetry_records or []
    telemetry_thresholds = telemetry_thresholds or {}
    log_records = log_records or []

    unknown_thresholds = set(telemetry_thresholds) - set(TELEMETRY_FEATURES)

    if unknown_thresholds:
        raise ValueError(
            f"Unknown telemetry threshold features: "
            f"{sorted(unknown_thresholds)}"
        )

    observations: list[EvidenceReference] = []
    anomaly_observations: list[EvidenceReference] = []
    limitations: list[str] = []

    # ---------------------------------------------------------
    # 1. Extract anomaly detection evidence.
    # ---------------------------------------------------------

    for source_index, source_data in enumerate(collected_evidence):
        if not isinstance(source_data, dict):
            limitations.append(
                f"Collected evidence item {source_index} is not a dictionary."
            )
            continue

        if source_data.get("source") != "anomaly_detection_model":
            continue

        anomaly_items = source_data.get("evidence", [])

        if not isinstance(anomaly_items, list):
            limitations.append("Anomaly evidence has an invalid structure.")
            continue

        for item_index, item in enumerate(anomaly_items):
            if not isinstance(item, dict):
                limitations.append(
                    f"Anomaly evidence item {item_index} is invalid."
                )
                continue

            mse = _finite_number(item.get("mse"))
            threshold = _finite_number(item.get("threshold"))

            if mse is None or threshold is None:
                limitations.append(
                    f"Anomaly evidence item {item_index} "
                    "has invalid MSE or threshold values."
                )
                continue

            timestamp = _parse_timestamp(item.get("detected_at"))

            if timestamp is None:
                limitations.append(
                    f"Anomaly evidence item {item_index} "
                    "has no valid timezone-aware detection timestamp."
                )

            reference = EvidenceReference(
                source="anomaly_detection_model",
                evidence_path=(
                    f"collected_evidence[{source_index}]"
                    f".evidence[{item_index}]"
                ),
                observation=(
                    f"Anomaly detection recorded MSE {mse} "
                    f"against threshold {threshold}; "
                    f"threshold exceeded: {mse > threshold}."
                ),
                observed_at=timestamp,
            )

            observations.append(reference)
            anomaly_observations.append(reference)

    # ---------------------------------------------------------
    # 2. Extract telemetry threshold exceedances.
    # ---------------------------------------------------------

    telemetry_observations: list[EvidenceReference] = []
    telemetry_records_without_timestamp = 0

    for record_index, record in enumerate(telemetry_records):
        if not isinstance(record, dict):
            limitations.append(
                f"Telemetry record {record_index} is invalid."
            )
            continue

        timestamp = _parse_timestamp(record.get("timestamp"))

        if timestamp is None:
            telemetry_records_without_timestamp += 1

        for feature, threshold_value in telemetry_thresholds.items():
            value = _finite_number(record.get(feature))
            threshold = _finite_number(threshold_value)

            if value is None or threshold is None:
                continue

            if value <= threshold:
                continue

            reference = EvidenceReference(
                source="telemetry_records",
                evidence_path=(
                    f"telemetry_records[{record_index}].{feature}"
                ),
                observation=(
                    f"Telemetry feature '{feature}' recorded value "
                    f"{value}, exceeding its configured threshold "
                    f"{threshold}."
                ),
                observed_at=timestamp,
            )

            observations.append(reference)
            telemetry_observations.append(reference)

    if telemetry_records_without_timestamp:
        total_telemetry_records = sum(
            isinstance(record, dict) for record in telemetry_records
        )

        limitations.append(
            f"{telemetry_records_without_timestamp} of "
            f"{total_telemetry_records} valid telemetry records have "
            "missing or invalid timezone-aware timestamps; "
            "temporal correlation with telemetry is unavailable."
        )

    # ---------------------------------------------------------
    # 3. Extract relevant system log observations.
    # ---------------------------------------------------------

    log_observations: list[EvidenceReference] = []

    for record_index, record in enumerate(log_records):
        if not isinstance(record, dict):
            limitations.append(
                f"Log record {record_index} is invalid."
            )
            continue

        level = record.get("level")

        if not isinstance(level, str):
            limitations.append(
                f"Log record {record_index} has an invalid level."
            )
            continue

        level = level.upper()

        if level not in {"ERROR", "CRITICAL", "WARNING"}:
            continue

        timestamp = _parse_timestamp(record.get("timestamp"))

        if timestamp is None:
            limitations.append(
                f"Relevant log record {record_index} "
                "has no valid timezone-aware timestamp."
            )

        message = record.get("message")

        if not isinstance(message, str) or not message.strip():
            limitations.append(
                f"Relevant log record {record_index} has no valid message."
            )
            continue

        reference = EvidenceReference(
            source="system_logs",
            evidence_path=f"log_records[{record_index}]",
            observation=f"{level} log: {message.strip()}",
            observed_at=timestamp,
        )

        observations.append(reference)
        log_observations.append(reference)

    # ---------------------------------------------------------
    # 4. Identify temporal proximity, when configured.
    # ---------------------------------------------------------

    correlations: list[dict[str, Any]] = []

    if correlation_window_seconds is None:
        limitations.append(
            "Temporal correlation was not performed because "
            "no correlation window was configured."
        )
    else:
        related_groups = [
            ("telemetry", telemetry_observations),
            ("logs", log_observations),
        ]

        for anomaly in anomaly_observations:
            if anomaly.observed_at is None:
                continue

            for evidence_type, candidates in related_groups:
                for candidate in candidates:
                    if candidate.observed_at is None:
                        continue

                    time_delta = abs(
                        (
                            candidate.observed_at - anomaly.observed_at
                        ).total_seconds()
                    )

                    if time_delta > correlation_window_seconds:
                        continue

                    correlations.append(
                        {
                            "anomaly_evidence_path": anomaly.evidence_path,
                            "related_evidence_path": candidate.evidence_path,
                            "related_evidence_type": evidence_type,
                            "time_delta_seconds": time_delta,
                            "relationship": "temporal_proximity_only",
                        }
                    )

    # ---------------------------------------------------------
    # 5. Return structured observations and limitations.
    # ---------------------------------------------------------

    return {
        "observation_count": len(observations),
        "observations": [
            observation.model_dump(mode="json")
            for observation in observations
        ],
        "correlation_window_seconds": correlation_window_seconds,
        "correlation_count": len(correlations),
        "correlations": correlations,
        "limitations": list(dict.fromkeys(limitations)),
        "causality_established": False,
    }
