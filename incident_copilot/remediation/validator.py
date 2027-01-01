
from collections.abc import Iterable

from incident_copilot.rca.schemas import RCAConclusion
from incident_copilot.remediation.action_registry import (
    validate_action_for_rca,
)
from incident_copilot.remediation.schemas import (
    RecommendationCategory,
    RemediationRecommendation,
)


def validate_recommendations(
    recommendations: Iterable[RemediationRecommendation],
    rca_conclusion: RCAConclusion,
) -> tuple[list[RemediationRecommendation], list[str]]:
    """Validate remediation recommendations against RCA and action policies."""
    if not isinstance(rca_conclusion, RCAConclusion):
        raise TypeError("rca_conclusion must be an RCAConclusion")

    if isinstance(recommendations, (str, bytes)):
        raise TypeError(
            "recommendations must be an iterable of recommendations"
        )

    try:
        recommendation_list = list(recommendations)
    except TypeError as exc:
        raise TypeError(
            "recommendations must be an iterable of recommendations"
        ) from exc

    valid_recommendations: list[RemediationRecommendation] = []
    validation_errors: list[str] = []
    seen_ids: set[str] = set()
    seen_actions = set()

    for index, recommendation in enumerate(recommendation_list):
        prefix = f"Recommendation {index + 1}"

        if not isinstance(recommendation, RemediationRecommendation):
            validation_errors.append(
                f"{prefix}: invalid recommendation object."
            )
            continue

        if recommendation.recommendation_id in seen_ids:
            validation_errors.append(
                f"{prefix}: duplicate recommendation ID "
                f"'{recommendation.recommendation_id}'."
            )
            continue

        seen_ids.add(recommendation.recommendation_id)

        if recommendation.action_type in seen_actions:
            validation_errors.append(
                f"{prefix}: duplicate action type "
                f"'{recommendation.action_type.value}'."
            )
            continue

        seen_actions.add(recommendation.action_type)

        # Enforce diagnostic-only policy before action registry validation.
        if (
            rca_conclusion == RCAConclusion.INSUFFICIENT_EVIDENCE
            and recommendation.category != RecommendationCategory.DIAGNOSTIC
        ):
            validation_errors.append(
                f"{prefix}: insufficient RCA evidence permits "
                "diagnostic recommendations only."
            )
            continue

        try:
            definition = validate_action_for_rca(
                recommendation.action_type,
                rca_conclusion,
            )
        except (TypeError, ValueError) as exc:
            validation_errors.append(f"{prefix}: {exc}")
            continue

        if recommendation.category != definition.category:
            validation_errors.append(
                f"{prefix}: category does not match the action registry."
            )
            continue

        if (
            definition.requires_supporting_evidence
            and not recommendation.supporting_evidence
        ):
            validation_errors.append(
                f"{prefix}: corrective action requires supporting RCA evidence."
            )
            continue

        if (
            recommendation.category
            in {
                RecommendationCategory.CORRECTIVE,
                RecommendationCategory.PREVENTIVE,
            }
            and not recommendation.supporting_evidence
        ):
            validation_errors.append(
                f"{prefix}: corrective and preventive recommendations "
                "require supporting RCA evidence."
            )
            continue

        if (
            rca_conclusion == RCAConclusion.INCONCLUSIVE
            and recommendation.risk_assessment.priority.value == "urgent"
        ):
            validation_errors.append(
                f"{prefix}: urgent priority is not allowed for "
                "inconclusive RCA."
            )
            continue

        if (
            definition.requires_rollback_plan
            and not recommendation.rollback_plan.available
        ):
            validation_errors.append(
                f"{prefix}: this action requires an available rollback plan."
            )
            continue

        valid_recommendations.append(recommendation)

    return valid_recommendations, validation_errors
