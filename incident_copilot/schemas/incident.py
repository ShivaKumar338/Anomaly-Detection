
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class IncidentSeverity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class IncidentStatus(str, Enum):
    OPEN = "open"
    INVESTIGATING = "investigating"
    MITIGATING = "mitigating"
    RESOLVED = "resolved"
    CLOSED = "closed"


class AnomalyEvidence(BaseModel):
    """Evidence produced by the anomaly detection model."""

    model_config = ConfigDict(extra="forbid")

    mse: float = Field(ge=0)
    threshold: float = Field(gt=0)

    model_name: str = "lstm_autoencoder"
    sequence_length: int = Field(default=40, gt=0)

    start_row: int = Field(ge=0)
    end_row: int = Field(ge=0)

    detected_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_anomaly_window(self):
        if self.end_row < self.start_row:
            raise ValueError("end_row cannot be before start_row")

        if self.mse <= self.threshold:
            raise ValueError("Anomaly evidence must exceed the threshold")

        return self

    @field_validator("detected_at")
    @classmethod
    def validate_detected_at(cls, value):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("detected_at must include timezone information")
        return value


class Incident(BaseModel):
    """Normalized incident used throughout the copilot."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(default_factory=lambda: str(uuid4()))

    machine_id: str = Field(min_length=1)
    severity: IncidentSeverity = IncidentSeverity.MEDIUM
    status: IncidentStatus = IncidentStatus.OPEN

    title: str = Field(min_length=1)
    description: str | None = None

    evidence: list[AnomalyEvidence] = Field(min_length=1)

    first_seen: datetime
    last_seen: datetime

    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator(
        "first_seen", "last_seen", "created_at", "updated_at"
    )
    @classmethod
    def validate_timestamps(cls, value):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Timestamps must include timezone information")
        return value

    @model_validator(mode="after")
    def validate_incident_timeline(self):
        if self.last_seen < self.first_seen:
            raise ValueError("last_seen cannot be before first_seen")

        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot be before created_at")

        return self
