
from datetime import UTC, datetime
from enum import Enum
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from incident_copilot.rca.schemas import (
    EvidenceReference,
    RCAConclusion,
)


def utc_now() -> datetime:
    return datetime.now(UTC)


class RemediationActionType(str, Enum):
    """Predefined remediation actions permitted by Phase 5."""

    COLLECT_DIAGNOSTICS = "collect_diagnostics"
    INSPECT_DEPENDENCY = "inspect_dependency"
    INCREASE_CAPACITY = "increase_capacity"
    ROLLBACK_DEPLOYMENT = "rollback_deployment"
    RESTART_SERVICE = "restart_service"
    ADJUST_RESOURCE_LIMITS = "adjust_resource_limits"
    REVIEW_CONFIGURATION = "review_configuration"
    MONITOR_SERVICE = "monitor_service"


class RecommendationCategory(str, Enum):
    DIAGNOSTIC = "diagnostic"
    CORRECTIVE = "corrective"
    PREVENTIVE = "preventive"


class RemediationRiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Reversibility(str, Enum):
    REVERSIBLE = "reversible"
    PARTIALLY_REVERSIBLE = "partially_reversible"
    IRREVERSIBLE = "irreversible"


class RecommendationPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class RemediationPlanStatus(str, Enum):
    READY = "ready"
    DIAGNOSTIC_ONLY = "diagnostic_only"
    BLOCKED = "blocked"


class RemediationRiskAssessment(BaseModel):
    """Structured risk assessment for a proposed action."""

    model_config = ConfigDict(extra="forbid")

    risk_level: RemediationRiskLevel
    priority: RecommendationPriority
    reversibility: Reversibility

    impact_description: str = Field(min_length=1)
    risk_rationale: str = Field(min_length=1)

    safeguards: list[str] = Field(default_factory=list)


class RollbackPlan(BaseModel):
    """Recovery instructions if a proposed action causes problems."""

    model_config = ConfigDict(extra="forbid")

    available: bool

    steps: list[str] = Field(default_factory=list)
    trigger_conditions: list[str] = Field(default_factory=list)

    recovery_notes: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_rollback(self):
        if self.available and not self.steps:
            raise ValueError(
                "An available rollback plan must contain steps"
            )

        if not self.available and self.steps:
            raise ValueError(
                "Unavailable rollback plans cannot contain steps"
            )

        return self


class RemediationRecommendation(BaseModel):
    """One validated recommendation for an incident."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    action_type: RemediationActionType
    category: RecommendationCategory

    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    rationale: str = Field(min_length=1)

    supporting_evidence: list[EvidenceReference] = Field(
        default_factory=list
    )

    prerequisites: list[str] = Field(default_factory=list)

    expected_outcome: str = Field(min_length=1)

    risk_assessment: RemediationRiskAssessment

    rollback_plan: RollbackPlan


class RemediationPlan(BaseModel):
    """Complete remediation recommendation result for an incident."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(min_length=1)

    rca_conclusion: RCAConclusion

    status: RemediationPlanStatus

    recommendations: list[RemediationRecommendation] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(default_factory=list)

    generated_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_plan(self):
        # Insufficient evidence must never produce corrective
        # or preventive recommendations.
        if self.rca_conclusion == RCAConclusion.INSUFFICIENT_EVIDENCE:
            if any(
                item.category != RecommendationCategory.DIAGNOSTIC
                for item in self.recommendations
            ):
                raise ValueError(
                    "Insufficient RCA evidence permits diagnostic "
                    "recommendations only"
                )

            if self.recommendations and (
                self.status != RemediationPlanStatus.DIAGNOSTIC_ONLY
            ):
                raise ValueError(
                    "Plans with insufficient RCA evidence must be "
                    "diagnostic_only"
                )

        # DIAGNOSTIC_ONLY plans must never contain corrective
        # or preventive recommendations, regardless of RCA conclusion.
        if self.status == RemediationPlanStatus.DIAGNOSTIC_ONLY and any(
            item.category != RecommendationCategory.DIAGNOSTIC
            for item in self.recommendations
        ):
            raise ValueError(
                "Diagnostic-only plans can contain diagnostic "
                "recommendations only"
            )

        # Corrective and preventive actions must have
        # traceable incident evidence.
        for item in self.recommendations:
            if (
                item.category != RecommendationCategory.DIAGNOSTIC
                and not item.supporting_evidence
            ):
                raise ValueError(
                    "Corrective and preventive recommendations "
                    "require supporting RCA evidence"
                )

        if (
            self.status == RemediationPlanStatus.READY
            and not self.recommendations
        ):
            raise ValueError(
                "A ready remediation plan must contain recommendations"
            )

        if (
            self.status == RemediationPlanStatus.BLOCKED
            and self.recommendations
        ):
            raise ValueError(
                "A blocked remediation plan cannot contain recommendations"
            )

        return self


class CandidateRecommendation(BaseModel):
    """Untrusted recommendation candidate returned by the LLM."""

    model_config = ConfigDict(extra="forbid")

    action_type: RemediationActionType
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=500)
    rationale: str = Field(min_length=1, max_length=500)

    supporting_evidence_ids: list[str] = Field(
        default_factory=list,
        max_length=3,
    )

    prerequisites: list[str] = Field(
        default_factory=list,
        max_length=5,
    )

    expected_outcome: str = Field(min_length=1, max_length=300)


class CandidateRecommendationOutput(BaseModel):
    """Structured response expected from the recommendation LLM."""

    model_config = ConfigDict(extra="forbid")

    recommendations: list[CandidateRecommendation] = Field(
        default_factory=list,
        max_length=5,
    )

    limitations: list[str] = Field(
        default_factory=list,
        max_length=5,
    )
