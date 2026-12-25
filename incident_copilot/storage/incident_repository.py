
import json
from datetime import datetime, timezone
from pathlib import Path

from incident_copilot.schemas.incident import Incident, IncidentStatus
from incident_copilot.storage.database import get_connection


class IncidentRepository:
    def __init__(self, database_path: Path | str | None = None):
        self.database_path = database_path

    def save(self, incident: Incident) -> Incident:
        with get_connection(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO incidents (
                    incident_id,
                    machine_id,
                    severity,
                    status,
                    title,
                    description,
                    first_seen,
                    last_seen,
                    created_at,
                    updated_at,
                    evidence_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    incident.incident_id,
                    incident.machine_id,
                    incident.severity.value,
                    incident.status.value,
                    incident.title,
                    incident.description,
                    incident.first_seen.isoformat(),
                    incident.last_seen.isoformat(),
                    incident.created_at.isoformat(),
                    incident.updated_at.isoformat(),
                    json.dumps(
                        [
                            evidence.model_dump(mode="json")
                            for evidence in incident.evidence
                        ]
                    ),
                ),
            )

        return incident

    def get_by_id(self, incident_id: str) -> Incident | None:
        with get_connection(self.database_path) as connection:
            row = connection.execute(
                "SELECT * FROM incidents WHERE incident_id = ?",
                (incident_id,),
            ).fetchone()

        if row is None:
            return None

        return self._row_to_incident(row)

    def list_all(
        self,
        machine_id: str | None = None,
        status: IncidentStatus | str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Incident]:

        if limit < 1 or offset < 0:
            raise ValueError(
                "limit must be positive and offset non-negative"
            )

        query = "SELECT * FROM incidents WHERE 1=1"
        parameters = []

        if machine_id is not None:
            query += " AND machine_id = ?"
            parameters.append(machine_id)

        if status is not None:
            validated_status = IncidentStatus(status)
            query += " AND status = ?"
            parameters.append(validated_status.value)

        query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        parameters.extend([limit, offset])

        with get_connection(self.database_path) as connection:
            rows = connection.execute(query, parameters).fetchall()

        return [
            self._row_to_incident(row)
            for row in rows
        ]

    def update_status(
        self,
        incident_id: str,
        new_status: IncidentStatus | str,
    ) -> Incident | None:

        validated_status = IncidentStatus(new_status)

        with get_connection(self.database_path) as connection:
            row = connection.execute(
                "SELECT * FROM incidents WHERE incident_id = ?",
                (incident_id,),
            ).fetchone()

            if row is None:
                return None

            updated_at = datetime.now(timezone.utc).isoformat()

            connection.execute(
                """
                UPDATE incidents
                SET status = ?, updated_at = ?
                WHERE incident_id = ?
                """,
                (
                    validated_status.value,
                    updated_at,
                    incident_id,
                ),
            )

            updated_row = connection.execute(
                "SELECT * FROM incidents WHERE incident_id = ?",
                (incident_id,),
            ).fetchone()

        return self._row_to_incident(updated_row)

    @staticmethod
    def _row_to_incident(row) -> Incident:
        return Incident.model_validate(
            {
                "incident_id": row["incident_id"],
                "machine_id": row["machine_id"],
                "severity": row["severity"],
                "status": row["status"],
                "title": row["title"],
                "description": row["description"],
                "first_seen": row["first_seen"],
                "last_seen": row["last_seen"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "evidence": json.loads(row["evidence_json"]),
            }
        )
