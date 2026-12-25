
from datetime import datetime

from incident_copilot.ingestion.event_normalizer import normalize_prediction
from incident_copilot.ingestion.incident_grouper import (
    group_overlapping_incidents,
)
from incident_copilot.ingestion.prediction_client import PredictionResult
from incident_copilot.schemas.incident import Incident
from incident_copilot.storage.incident_repository import IncidentRepository


class IncidentIntakeService:
    """
    Coordinates prediction normalization, incident grouping,
    and persistence for one inference batch.
    """

    def __init__(
        self,
        repository: IncidentRepository,
        max_gap_rows: int = 0,
    ):
        if max_gap_rows < 0:
            raise ValueError("max_gap_rows cannot be negative")

        self.repository = repository
        self.max_gap_rows = max_gap_rows

    def process_batch(
        self,
        machine_id: str,
        predictions: list[tuple[PredictionResult, int, int]],
        detected_at: datetime | None = None,
    ) -> list[Incident]:
        """
        Process predictions from a single inference batch.

        Each tuple contains:
            (prediction_result, start_row, end_row)

        Normal predictions are ignored.
        Anomalous predictions are normalized, grouped,
        and persisted.

        Grouping is deliberately scoped to this batch so that
        row numbers from separate uploads cannot accidentally
        merge unrelated incidents.
        """

        if not machine_id.strip():
            raise ValueError("machine_id cannot be empty")

        incidents = []

        for result, start_row, end_row in predictions:
            incident = normalize_prediction(
                result=result,
                machine_id=machine_id,
                start_row=start_row,
                end_row=end_row,
                detected_at=detected_at,
            )

            if incident is not None:
                incidents.append(incident)

        if not incidents:
            return []

        grouped_incidents = group_overlapping_incidents(
            incidents,
            max_gap_rows=self.max_gap_rows,
        )

        saved_incidents = []

        for incident in grouped_incidents:
            saved_incidents.append(
                self.repository.save(incident)
            )

        return saved_incidents
