
from collections import defaultdict

from incident_copilot.schemas.incident import Incident


def group_overlapping_incidents(
    incidents: list[Incident],
    max_gap_rows: int = 0,
) -> list[Incident]:
    """
    Merge incidents whose row windows overlap or are within max_gap_rows.

    Grouping is limited to the supplied list, which must represent one
    inference batch. Incidents from separate uploads must not be mixed.
    """
    if max_gap_rows < 0:
        raise ValueError("max_gap_rows cannot be negative")

    incidents_by_machine: dict[str, list[Incident]] = defaultdict(list)

    for incident in incidents:
        incidents_by_machine[incident.machine_id].append(incident)

    grouped_results: list[Incident] = []

    for machine_id, machine_incidents in incidents_by_machine.items():
        machine_incidents.sort(
            key=lambda incident: (
                min(e.start_row for e in incident.evidence),
                max(e.end_row for e in incident.evidence),
            )
        )

        current_group: list[Incident] = []
        current_end = -1

        for incident in machine_incidents:
            incident_start = min(e.start_row for e in incident.evidence)
            incident_end = max(e.end_row for e in incident.evidence)

            if not current_group:
                current_group = [incident]
                current_end = incident_end
                continue

            gap = incident_start - current_end - 1

            if gap <= max_gap_rows:
                current_group.append(incident)
                current_end = max(current_end, incident_end)
            else:
                grouped_results.append(_merge_group(current_group))
                current_group = [incident]
                current_end = incident_end

        if current_group:
            grouped_results.append(_merge_group(current_group))

    return grouped_results


def _merge_group(incidents: list[Incident]) -> Incident:
    """Merge one connected group while retaining all anomaly evidence."""
    if len(incidents) == 1:
        return incidents[0]

    ordered_incidents = sorted(
        incidents,
        key=lambda incident: min(e.start_row for e in incident.evidence),
    )

    first = ordered_incidents[0]

    evidence = sorted(
        [item for incident in ordered_incidents for item in incident.evidence],
        key=lambda item: (item.start_row, item.end_row, item.detected_at),
    )

    return Incident(
        incident_id=first.incident_id,
        machine_id=first.machine_id,
        severity=first.severity,
        status=first.status,
        title=first.title,
        description=first.description,
        evidence=evidence,
        first_seen=min(i.first_seen for i in ordered_incidents),
        last_seen=max(i.last_seen for i in ordered_incidents),
        created_at=min(i.created_at for i in ordered_incidents),
        updated_at=max(i.updated_at for i in ordered_incidents),
    )
