
import math
from datetime import datetime, timedelta
from typing import Any, Literal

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
from incident_copilot.rca.schemas import RCAReport
from incident_copilot.rca.workflow import create_rca_workflow
from incident_copilot.remediation.workflow import (
    create_remediation_workflow,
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


def _resolve_log_time_window(
    incident: Incident,
    start_time: datetime | None,
    end_time: datetime | None,
) -> tuple[datetime, datetime]:
    """
    Resolve log collection boundaries using the incident timeline.

    Explicitly supplied boundaries take precedence. Missing boundaries
    default to five minutes before first_seen and five minutes after
    last_seen.
    """

    default_start = incident.first_seen - timedelta(minutes=5)
    default_end = incident.last_seen + timedelta(minutes=5)

    resolved_start = (
        start_time if start_time is not None else default_start
    )
    resolved_end = (
        end_time if end_time is not None else default_end
    )

    if resolved_start > resolved_end:
        raise HTTPException(
            status_code=422,
            detail="log_start_time cannot be after log_end_time",
        )

    return resolved_start, resolved_end


# ============================================================
# REQUEST SCHEMAS
# ============================================================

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


class InvestigationSnapshot(BaseModel):
    """Validated result returned by the Phase 2 investigation endpoint."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str

    incident_context: dict[str, Any] = Field(
        default_factory=dict
    )

    investigation_plan: list[str] = Field(
        default_factory=list
    )

    collected_evidence: list[dict[str, Any]] = Field(
        default_factory=list
    )

    anomaly_evidence_status: Literal[
        "pending",
        "completed",
        "unavailable",
        "failed",
    ]

    telemetry_evidence_status: Literal[
        "pending",
        "completed",
        "unavailable",
        "failed",
    ]

    log_evidence_status: Literal[
        "pending",
        "completed",
        "unavailable",
        "failed",
    ]

    investigation_status: Literal[
        "pending",
        "in_progress",
        "completed",
        "failed",
    ]

    errors: list[str] = Field(
        default_factory=list
    )


class RCARequest(BaseModel):
    """Phase 2 result and original source data required by RCA."""

    model_config = ConfigDict(extra="forbid")

    investigation: InvestigationSnapshot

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


class RemediationRequest(BaseModel):
    """Validated RCA report submitted for remediation planning."""

    model_config = ConfigDict(extra="forbid")

    rca_report: RCAReport


# ============================================================
# INCIDENT INGESTION
# ============================================================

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


# ============================================================
# PHASE 2 — AGENTIC INVESTIGATION
# ============================================================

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

    log_start_time, log_end_time = _resolve_log_time_window(
        incident,
        payload.log_start_time,
        payload.log_end_time,
    )

    initial_state = {
        "incident_id": incident_id,
        "incident_context": {},
        "investigation_plan": [],
        "collected_evidence": [],
        "telemetry_records": payload.telemetry_records,
        "telemetry_thresholds": payload.telemetry_thresholds,
        "log_records": payload.log_records,
        "log_start_time": log_start_time,
        "log_end_time": log_end_time,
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


# ============================================================
# PHASE 3 — ROOT CAUSE ANALYSIS
# ============================================================

@router.post("/{incident_id}/rca")
def analyze_incident_root_cause(
    incident_id: str,
    payload: RCARequest,
):
    """
    Execute the RCA LangGraph workflow using a completed
    Phase 2 investigation result and its original source data.

    RCA is observational:
    - It does not rerun Phase 2 investigation.
    - It does not update incident lifecycle status.
    - It does not execute remediation.
    """

    # --------------------------------------------------------
    # 1. Verify that the incident exists.
    # --------------------------------------------------------

    incident = repository.get_by_id(incident_id)

    if incident is None:
        raise HTTPException(
            status_code=404,
            detail="Incident not found",
        )

    log_start_time, log_end_time = _resolve_log_time_window(
        incident,
        payload.log_start_time,
        payload.log_end_time,
    )

    investigation = payload.investigation

    # --------------------------------------------------------
    # 2. Validate incident identity.
    # --------------------------------------------------------

    if investigation.incident_id != incident_id:
        raise HTTPException(
            status_code=422,
            detail=(
                "Investigation incident ID does not match "
                "the URL incident ID"
            ),
        )

    # --------------------------------------------------------
    # 3. Only completed investigations can enter RCA.
    # --------------------------------------------------------

    if investigation.investigation_status != "completed":
        raise HTTPException(
            status_code=409,
            detail=(
                "RCA requires a completed investigation. "
                f"Current status: "
                f"{investigation.investigation_status}"
            ),
        )

    # --------------------------------------------------------
    # 4. Preserve missing or unavailable source limitations.
    # --------------------------------------------------------

    limitations = []

    source_statuses = {
        "anomaly detection": investigation.anomaly_evidence_status,
        "telemetry": investigation.telemetry_evidence_status,
        "system logs": investigation.log_evidence_status,
    }

    for source, status in source_statuses.items():
        if status != "completed":
            limitations.append(
                f"{source.capitalize()} evidence status: {status}."
            )

    if investigation.errors:
        limitations.append(
            "Phase 2 investigation reported: "
            + "; ".join(investigation.errors)
        )

    # --------------------------------------------------------
    # 5. Construct the RCA workflow state.
    # --------------------------------------------------------

    initial_state = {
        "incident_id": incident_id,
        "incident_context": investigation.incident_context,
        "collected_evidence": investigation.collected_evidence,
        "telemetry_records": payload.telemetry_records,
        "telemetry_thresholds": payload.telemetry_thresholds,
        "log_records": payload.log_records,
        "log_start_time": log_start_time,
        "log_end_time": log_end_time,
        "anomaly_evidence_status": (
            investigation.anomaly_evidence_status
        ),
        "telemetry_evidence_status": (
            investigation.telemetry_evidence_status
        ),
        "log_evidence_status": (
            investigation.log_evidence_status
        ),
        "rca_status": "pending",
        "correlation_result": {},
        "reasoning_result": None,
        "validated_reasoning": None,
        "hypotheses": [],
        "selected_hypothesis_id": None,
        "conclusion": None,
        "summary": None,
        "limitations": limitations,
        "rca_report": None,
        "errors": [],
    }

    # --------------------------------------------------------
    # 6. Execute the RCA workflow.
    # --------------------------------------------------------

    try:
        workflow = create_rca_workflow()
        result = workflow.invoke(initial_state)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"RCA workflow execution failed: {exc}",
        ) from exc

    # --------------------------------------------------------
    # 7. Handle workflow failures.
    # --------------------------------------------------------

    if result.get("rca_status") == "failed":
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Root cause analysis failed",
                "errors": result.get("errors", []),
            },
        )

    report = result.get("rca_report")

    if report is None:
        raise HTTPException(
            status_code=500,
            detail=(
                "RCA workflow completed without producing a report"
            ),
        )

    # --------------------------------------------------------
    # 8. Return the RCA report.
    # --------------------------------------------------------

    return {
        "incident_id": incident_id,
        "rca_status": result["rca_status"],
        "report": report.model_dump(mode="json"),
        "errors": result.get("errors", []),
    }


# ============================================================
# PHASE 5 — REMEDIATION RECOMMENDATIONS
# ============================================================

@router.post("/{incident_id}/remediation")
def recommend_incident_remediation(
    incident_id: str,
    payload: RemediationRequest,
):
    """
    Generate a risk-assessed remediation plan from a validated RCA report.

    Remediation is recommendation-only:
    - It does not rerun RCA.
    - It does not execute recommended actions.
    - It does not update incident lifecycle status.
    """

    # --------------------------------------------------------
    # 1. Verify that the incident exists.
    # --------------------------------------------------------

    incident = repository.get_by_id(incident_id)

    if incident is None:
        raise HTTPException(
            status_code=404,
            detail="Incident not found",
        )

    # --------------------------------------------------------
    # 2. Validate RCA report identity.
    # --------------------------------------------------------

    report = payload.rca_report

    if report.incident_id != incident_id:
        raise HTTPException(
            status_code=422,
            detail=(
                "RCA report incident ID does not match "
                "the URL incident ID"
            ),
        )

    # --------------------------------------------------------
    # 3. Construct trusted incident context.
    # --------------------------------------------------------

    incident_context = {
        "machine_id": incident.machine_id,
        "severity": incident.severity.value,
        "status": incident.status.value,
        "title": incident.title,
        "description": incident.description,
        "first_seen": incident.first_seen.isoformat(),
        "last_seen": incident.last_seen.isoformat(),
    }

    # --------------------------------------------------------
    # 4. Construct the remediation workflow state.
    # --------------------------------------------------------

    initial_state = {
        "rca_report": report,
        "incident_id": incident_id,
        "incident_context": incident_context,
        "candidate_recommendations": [],
        "recommendations": [],
        "validation_errors": [],
        "limitations": list(report.limitations),
        "remediation_status": "pending",
        "remediation_plan": None,
        "errors": [],
    }

    # --------------------------------------------------------
    # 5. Execute the independent remediation workflow.
    # --------------------------------------------------------

    try:
        workflow = create_remediation_workflow()
        result = workflow.invoke(initial_state)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Remediation workflow execution failed: {exc}",
        ) from exc

    # --------------------------------------------------------
    # 6. Verify that a remediation plan was produced.
    # --------------------------------------------------------

    plan = result.get("remediation_plan")

    if plan is None:
        raise HTTPException(
            status_code=500,
            detail=(
                "Remediation workflow completed without "
                "producing a remediation plan"
            ),
        )

    # --------------------------------------------------------
    # 7. Return the recommendation-only result.
    # --------------------------------------------------------

    return {
        "incident_id": incident_id,
        "remediation_status": result.get(
            "remediation_status",
            "unknown",
        ),
        "plan": plan.model_dump(mode="json"),
        "errors": result.get("errors", []),
    }


# ============================================================
# INCIDENT RETRIEVAL
# ============================================================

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


# ============================================================
# INCIDENT STATUS MANAGEMENT
# ============================================================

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
