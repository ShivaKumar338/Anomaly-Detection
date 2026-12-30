
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from incident_copilot.storage.database import get_connection


class KnowledgeRepository:
    """Persistence layer for knowledge documents and their chunks."""

    def __init__(self, database_path: Path | str | None = None):
        self.database_path = database_path

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(UTC).isoformat()

    def save_document(
        self,
        *,
        document_id: str,
        title: str,
        source_name: str,
        source_type: str,
        content_hash: str,
        chunks: list[dict[str, Any]],
        source_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Save a document and all its chunks atomically.

        If a document with the same content hash already exists,
        return that document without inserting duplicate chunks.
        """

        if not content_hash or not content_hash.strip():
            raise ValueError("content_hash cannot be empty")

        if not document_id.strip():
            raise ValueError("document_id cannot be empty")

        if not title.strip():
            raise ValueError("title cannot be empty")

        if not source_name.strip():
            raise ValueError("source_name cannot be empty")

        if source_type not in {"synthetic", "uploaded", "manual"}:
            raise ValueError("Unsupported knowledge source type")

        if not chunks:
            raise ValueError("A document must contain at least one chunk")

        now = self._timestamp()
        metadata_json = json.dumps(metadata or {}, sort_keys=True)

        with get_connection(self.database_path) as connection:
            existing = connection.execute(
                """
                SELECT *
                FROM knowledge_documents
                WHERE content_hash = ?
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (content_hash,),
            ).fetchone()

            if existing is not None:
                return self._document_with_chunk_count(
                    connection,
                    existing,
                )

            connection.execute(
                """
                INSERT INTO knowledge_documents (
                    document_id,
                    title,
                    source_name,
                    source_type,
                    source_path,
                    content_hash,
                    status,
                    metadata_json,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                """,
                (
                    document_id,
                    title,
                    source_name,
                    source_type,
                    source_path,
                    content_hash,
                    metadata_json,
                    now,
                    now,
                ),
            )

            seen_indices = set()
            seen_ids = set()

            for chunk in chunks:
                chunk_id = chunk.get("chunk_id")
                chunk_index = chunk.get("chunk_index")
                content = chunk.get("content")

                if not isinstance(chunk_id, str) or not chunk_id.strip():
                    raise ValueError("Every chunk needs a valid chunk_id")

                if chunk_id in seen_ids:
                    raise ValueError("Duplicate chunk_id in document")

                if (
                    not isinstance(chunk_index, int)
                    or isinstance(chunk_index, bool)
                    or chunk_index < 0
                ):
                    raise ValueError("chunk_index must be non-negative")

                if chunk_index in seen_indices:
                    raise ValueError("Duplicate chunk_index in document")

                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Chunk content cannot be empty")

                token_count = chunk.get("token_count")

                if token_count is not None and (
                    not isinstance(token_count, int)
                    or isinstance(token_count, bool)
                    or token_count < 0
                ):
                    raise ValueError("token_count must be non-negative")

                chunk_metadata = json.dumps(
                    chunk.get("metadata") or {},
                    sort_keys=True,
                )

                connection.execute(
                    """
                    INSERT INTO knowledge_chunks (
                        chunk_id,
                        document_id,
                        chunk_index,
                        content,
                        token_count,
                        metadata_json,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        document_id,
                        chunk_index,
                        content,
                        token_count,
                        chunk_metadata,
                        now,
                    ),
                )

                seen_ids.add(chunk_id)
                seen_indices.add(chunk_index)

            document = connection.execute(
                """
                SELECT *
                FROM knowledge_documents
                WHERE document_id = ?
                """,
                (document_id,),
            ).fetchone()

            return self._document_with_chunk_count(
                connection,
                document,
            )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with get_connection(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT *
                FROM knowledge_documents
                WHERE document_id = ?
                """,
                (document_id,),
            ).fetchone()

            if row is None:
                return None

            return self._document_with_chunk_count(connection, row)

    def get_by_content_hash(
        self,
        content_hash: str,
    ) -> dict[str, Any] | None:
        with get_connection(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT *
                FROM knowledge_documents
                WHERE content_hash = ?
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (content_hash,),
            ).fetchone()

            if row is None:
                return None

            return self._document_with_chunk_count(connection, row)

    def list_documents(
        self,
        *,
        status: str | None = "active",
        source_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if limit < 1 or offset < 0:
            raise ValueError("Invalid pagination parameters")

        if status is not None and status not in {"active", "archived"}:
            raise ValueError("Invalid document status")

        if source_type is not None and source_type not in {
            "synthetic",
            "uploaded",
            "manual",
        }:
            raise ValueError("Invalid source type")

        query = """
            SELECT *
            FROM knowledge_documents
            WHERE 1 = 1
        """
        parameters: list[Any] = []

        if status is not None:
            query += " AND status = ?"
            parameters.append(status)

        if source_type is not None:
            query += " AND source_type = ?"
            parameters.append(source_type)

        query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        parameters.extend([limit, offset])

        with get_connection(self.database_path) as connection:
            rows = connection.execute(query, parameters).fetchall()

            return [
                self._document_with_chunk_count(connection, row)
                for row in rows
            ]

    def get_chunks(
        self,
        document_id: str,
    ) -> list[dict[str, Any]]:
        with get_connection(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM knowledge_chunks
                WHERE document_id = ?
                ORDER BY chunk_index ASC
                """,
                (document_id,),
            ).fetchall()

        return [
            {
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "chunk_index": row["chunk_index"],
                "content": row["content"],
                "token_count": row["token_count"],
                "embedding": row["embedding"],
                "embedding_model": row["embedding_model"],
                "embedding_dimensions": row["embedding_dimensions"],
                "metadata": json.loads(row["metadata_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def save_chunk_embedding(
        self,
        *,
        chunk_id: str,
        embedding: bytes,
        embedding_model: str,
        embedding_dimensions: int,
    ) -> bool:
        """Persist an embedding for an existing knowledge chunk."""

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("chunk_id cannot be empty")

        if not isinstance(embedding, bytes) or not embedding:
            raise ValueError("Embedding must be non-empty bytes")

        if (
            not isinstance(embedding_model, str)
            or not embedding_model.strip()
        ):
            raise ValueError("embedding_model cannot be empty")

        if (
            not isinstance(embedding_dimensions, int)
            or isinstance(embedding_dimensions, bool)
            or embedding_dimensions < 1
        ):
            raise ValueError("embedding_dimensions must be positive")

        with get_connection(self.database_path) as connection:
            cursor = connection.execute(
                """
                UPDATE knowledge_chunks
                SET embedding = ?,
                    embedding_model = ?,
                    embedding_dimensions = ?
                WHERE chunk_id = ?
                """,
                (
                    embedding,
                    embedding_model,
                    embedding_dimensions,
                    chunk_id,
                ),
            )

            return cursor.rowcount > 0

    def archive_document(self, document_id: str) -> bool:
        with get_connection(self.database_path) as connection:
            cursor = connection.execute(
                """
                UPDATE knowledge_documents
                SET status = 'archived',
                    updated_at = ?
                WHERE document_id = ?
                """,
                (self._timestamp(), document_id),
            )

            return cursor.rowcount > 0

    @staticmethod
    def _document_with_chunk_count(
        connection,
        row,
    ) -> dict[str, Any]:
        chunk_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM knowledge_chunks
            WHERE document_id = ?
            """,
            (row["document_id"],),
        ).fetchone()[0]

        return {
            "document_id": row["document_id"],
            "title": row["title"],
            "source_name": row["source_name"],
            "source_type": row["source_type"],
            "source_path": row["source_path"],
            "content_hash": row["content_hash"],
            "status": row["status"],
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "chunk_count": chunk_count,
        }
