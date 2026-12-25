
from datetime import datetime

from incident_copilot.schemas.incident import (
    AnomalyEvidence,
    Incident,
    IncidentSeverity,
    utc_now,
)
from incident_copilot.ingestion.prediction_client import PredictionResult


def normalize_prediction(
    result: PredictionResult,
    machine_id: str,
    start_row: int,
    end_row: int,
    detected_at: datetime | None = None,
) -> Incident | None:
    """
    Convert an ML prediction into a normalized incident.

    Normal predictions are ignored.
    Anomalous predictions become incidents.
    """

    if not result.is_anomaly:
        return None

    timestamp = detected_at or utc_now()

    evidence = AnomalyEvidence(
        mse=result.mse,
        threshold=result.threshold,
        model_name="lstm_autoencoder",
        sequence_length=40,
        start_row=start_row,
        end_row=end_row,
        detected_at=timestamp,
    )

    return Incident(
        machine_id=machine_id,
        title=f"Anomaly detected on {machine_id}",
        description=(
            f"LSTM Autoencoder detected an anomaly. "
            f"Reconstruction error: {result.mse:.6f}; "
            f"threshold: {result.threshold:.6f}."
        ),
        severity=IncidentSeverity.MEDIUM,
        evidence=[evidence],
        first_seen=timestamp,
        last_seen=timestamp,
    )
