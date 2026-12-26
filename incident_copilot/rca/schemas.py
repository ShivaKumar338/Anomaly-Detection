from datetime import datetime, timezone
from enum import Enum
from typing import Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RCAConclusion(str, Enum):
    LIKELY = "likely"
    INCONCLUSIVE = "inconclusive"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class EvidenceReference(BaseModel):
    """A reference to evidence collected during an investigation."""

    model_config = ConfigDict(extra="forbid")

    source: Literal[
        "anomaly_detection_model",
        "telemetry_records",
        "system_logs",
        "incident_context",
    ]

    # Path identifying the evidence within the collected evidence structure.
    evidence_path: str = Field(min_length=1)

    # A concise description of the actual observation.
    observation: str = Field(min_length=1)

    observed_at: datetime | None = None

    @field_validator("observed_at")
    @classmethod
    def validate_observed_at(cls, value):
        if value is not None and (
            value.tzinfo is None or value.utcoffset() is None
        ):
            raise ValueError("observed_at must include timezone information")
        return value


class RootCauseHypothesis(BaseModel):
    """One candidate explanation for an incident."""

    model_config = ConfigDict(extra="forbid")

    hypothesis_id: str = Field(default_factory=lambda: str(uuid4()))

    title: str = Field(min_length=1)
    explanation: str = Field(min_length=1)

    supporting_evidence: list[EvidenceReference] = Field(default_factory=list)
    contradicting_evidence: list[EvidenceReference] = Field(default_factory=list)

    missing_evidence: list[str] = Field(default_factory=list)

    # A reasoning estimate, not a calibrated probability.
    confidence_estimate: float = Field(ge=0.0, le=1.0)

    confidence_level: Literal["low", "medium", "high"]


class RCAReport(BaseModel):
    """Structured root cause analysis result for an incident."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(min_length=1)

    conclusion: RCAConclusion

    summary: str = Field(min_length=1)

    hypotheses: list[RootCauseHypothesis] = Field(min_length=1)

    selected_hypothesis_id: str | None = None

    limitations: list[str] = Field(default_factory=list)

    generated_at: datetime = Field(default_factory=utc_now)

    @field_validator("generated_at")
    @classmethod
    def validate_generated_at(cls, value):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("generated_at must include timezone information")
        return value

    @model_validator(mode="after")
    def validate_selected_hypothesis(self):
        hypothesis_ids = {
            hypothesis.hypothesis_id for hypothesis in self.hypotheses
        }

        if (
            self.selected_hypothesis_id is not None
            and self.selected_hypothesis_id not in hypothesis_ids
        ):
            raise ValueError(
                "selected_hypothesis_id must reference an existing hypothesis"
            )

        if (
            self.conclusion == RCAConclusion.LIKELY
            and self.selected_hypothesis_id is None
        ):
            raise ValueError(
                "A likely conclusion must identify a selected hypothesis"
            )

        return self
