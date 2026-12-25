from typing import Any

from incident_copilot.schemas.incident import Incident
from incident_copilot.storage.incident_repository import IncidentRepository


class IncidentNotFoundError(LookupError):
    """Raised when an incident cannot be found in storage."""


def load_incident_context(
    incident_id: str,
    repository: IncidentRepository,
) -> dict[str, Any]:
    """
    Retrieve an incident and convert it into a JSON-compatible context
    for the LangGraph investigation workflow.
    """

    if not incident_id.strip():
        raise ValueError("incident_id cannot be empty")

    incident: Incident | None = repository.get_by_id(incident_id)

    if incident is None:
        raise IncidentNotFoundError(
            f"Incident '{incident_id}' was not found."
        )

    return incident.model_dump(mode="json")