
import math
from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from incident_copilot.ingestion.prediction_client import PredictionResult
from incident_copilot.investigation.workflow import (
    create_investigation_workflow,
)
from incident_copilot.schemas.incident import (
    Incident,
    IncidentStatus,
)
from incident_copilot.services.incident_intake import (
    IncidentIntakeService,
)
from incident_copilot.storage.incident_repository import (
    IncidentRepository,
)


router = APIRouter(
    prefix="/api/incidents",
    tags=["Incidents"],
)

repository = IncidentRepository()

# Registered by app.py using the existing ML inference function.
_prediction_function = None
_default_threshold = 0.00035


def set_prediction_function(function, default_threshold):
    """Register the existing ML prediction function."""
    global _prediction_function, _default_threshold

    _prediction_function = function
    _default_threshold = default_threshold


class PredictionWindow(BaseModel):
    """One 40-row telemetry window and its original row positions."""

    model_config = ConfigDict(extra="forbid")

    start_row: int = Field(ge=0)
    end_row: int = Field(ge=0)
    sequence: list[list[float]] = Field(min_length=40, max_length=40)

    @field_validator("sequence")
    @classmethod
    def validate_sequence(cls, sequence):
        for row in sequence:
            if len(row) != 11:
                raise ValueError(
                    "Every telemetry row must contain exactly 11 features"
                )

            if not all(math.isfinite(value) for value in row):
                raise ValueError(
                    "Telemetry values must be finite numbers"
                )

        return sequence

    @model_validator(mode="after")
    def validate_window_range(self):
        if self.end_row - self.start_row != 39:
            raise ValueError(
                "A 40-row window must have end_row = start_row + 39"
            )

        return self


class IngestIncidentsRequest(BaseModel):
    """Telemetry windows submitted for anomaly detection."""

    model_config = ConfigDict(extra="forbid")

    machine_id: str = Field(min_length=1)
    windows: list[PredictionWindow] = Field(min_length=1)
    threshold: float | None = Field(default=None, gt=0)

    @field_validator("machine_id")
    @classmethod
    def validate_machine_id(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("machine_id cannot be empty")

        return value


class UpdateIncidentStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_status: IncidentStatus


class InvestigationRequest(BaseModel):
    """Optional telemetry and log data for incident investigation."""

    model_config = ConfigDict(extra="forbid")

    telemetry_records: list[dict[str, Any]] = Field(
        default_factory=list
    )

    telemetry_thresholds: dict[str, float] = Field(
        default_factory=dict
    )

    log_records: list[dict[str, Any]] = Field(
        default_factory=list
    )

    log_start_time: datetime | None = None
    log_end_time: datetime | None = None


@router.post("/ingest", response_model=list[Incident], status_code=200)
def ingest_incidents(payload: IngestIncidentsRequest):
    """
    Run batch ML predictions and create grouped incidents.

    Normal predictions are ignored. Overlapping anomaly windows
    are grouped and persisted as incidents.
    """

    if _prediction_function is None:
        raise HTTPException(
            status_code=503,
            detail="ML prediction function has not been initialized",
        )

    threshold = (
        payload.threshold
        if payload.threshold is not None
        else _default_threshold
    )

    sequences = [
        window.sequence
        for window in payload.windows
    ]

    try:
        raw_results = _prediction_function(
            sequences,
            threshold,
        )

        if len(raw_results) != len(payload.windows):
            raise ValueError(
                "ML prediction count does not match input window count"
            )

        predictions = []

        for window, raw_result in zip(payload.windows, raw_results):
            result = PredictionResult.model_validate(raw_result)

            predictions.append(
                (
                    result,
                    window.start_row,
                    window.end_row,
                )
            )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"ML prediction processing failed: {exc}",
        ) from exc

    intake_service = IncidentIntakeService(
        repository=repository,
    )

    return intake_service.process_batch(
        machine_id=payload.machine_id,
        predictions=predictions,
    )


@router.post("/{incident_id}/investigate")
def investigate_incident(
    incident_id: str,
    payload: InvestigationRequest,
):
    """
    Execute the LangGraph investigation workflow for an incident.

    Investigation is observational:
    - It does not update incident status.
    - It does not perform root cause analysis.
    - It does not execute remediation.
    """

    incident = repository.get_by_id(incident_id)

    if incident is None:
        raise HTTPException(
            status_code=404,
            detail="Incident not found",
        )

    initial_state = {
        "incident_id": incident_id,
        "incident_context": {},
        "investigation_plan": [],
        "collected_evidence": [],
        "telemetry_records": payload.telemetry_records,
        "telemetry_thresholds": payload.telemetry_thresholds,
        "log_records": payload.log_records,
        "log_start_time": payload.log_start_time,
        "log_end_time": payload.log_end_time,
        "anomaly_evidence_status": "pending",
        "telemetry_evidence_status": "pending",
        "log_evidence_status": "pending",
        "investigation_status": "pending",
        "errors": [],
    }

    try:
        workflow = create_investigation_workflow(repository)
        result = workflow.invoke(initial_state)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Investigation workflow execution failed: {exc}",
        ) from exc

    return {
        "incident_id": result["incident_id"],
        "incident_context": result.get("incident_context", {}),
        "investigation_plan": result.get("investigation_plan", []),
        "collected_evidence": result.get("collected_evidence", []),
        "anomaly_evidence_status": result.get(
            "anomaly_evidence_status", "pending"
        ),
        "telemetry_evidence_status": result.get(
            "telemetry_evidence_status", "pending"
        ),
        "log_evidence_status": result.get(
            "log_evidence_status", "pending"
        ),
        "investigation_status": result["investigation_status"],
        "errors": result.get("errors", []),
    }


@router.get("/", response_model=list[Incident])
def list_incidents(
    machine_id: str | None = None,
    status: IncidentStatus | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    """List incidents with optional machine and status filters."""

    return repository.list_all(
        machine_id=machine_id,
        status=status,
        limit=limit,
        offset=offset,
    )


@router.get("/{incident_id}", response_model=Incident)
def get_incident(incident_id: str):
    """Retrieve one incident by its ID."""

    incident = repository.get_by_id(incident_id)

    if incident is None:
        raise HTTPException(
            status_code=404,
            detail="Incident not found",
        )

    return incident


@router.patch("/{incident_id}/status", response_model=Incident)
def update_incident_status(
    incident_id: str,
    payload: UpdateIncidentStatusRequest,
):
    """Update the status of an existing incident."""

    incident = repository.update_status(
        incident_id=incident_id,
        new_status=payload.new_status,
    )

    if incident is None:
        raise HTTPException(
            status_code=404,
            detail="Incident not found",
        )

    return incident
