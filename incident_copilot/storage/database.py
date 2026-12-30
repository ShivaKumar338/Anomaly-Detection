
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "data" / "incident_copilot.db"


def get_connection(
    database_path: Path | str | None = None,
) -> sqlite3.Connection:
    path = Path(database_path) if database_path else DATABASE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row

    # Enforce foreign-key relationships on every connection.
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")

    return connection


def initialize_database(
    database_path: Path | str | None = None,
) -> None:
    with get_connection(database_path) as connection:

        # --------------------------------------------------
        # Existing incident storage - unchanged
        # --------------------------------------------------

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS incidents (
                incident_id TEXT PRIMARY KEY,
                machine_id TEXT NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                evidence_json TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_incidents_machine_id
            ON incidents(machine_id)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_incidents_status
            ON incidents(status)
            """
        )

        # --------------------------------------------------
        # Knowledge documents
        # --------------------------------------------------

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_documents (
                document_id TEXT PRIMARY KEY,

                title TEXT NOT NULL,
                source_name TEXT NOT NULL,

                source_type TEXT NOT NULL
                    CHECK (
                        source_type IN (
                            'synthetic',
                            'uploaded',
                            'manual'
                        )
                    ),

                source_path TEXT,
                content_hash TEXT,

                status TEXT NOT NULL DEFAULT 'active'
                    CHECK (
                        status IN (
                            'active',
                            'archived'
                        )
                    ),

                metadata_json TEXT NOT NULL DEFAULT '{}',

                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_knowledge_documents_status
            ON knowledge_documents(status)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_knowledge_documents_source_type
            ON knowledge_documents(source_type)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_knowledge_documents_content_hash
            ON knowledge_documents(content_hash)
            """
        )

        # --------------------------------------------------
        # Knowledge chunks and embeddings
        # --------------------------------------------------

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                chunk_id TEXT PRIMARY KEY,

                document_id TEXT NOT NULL,

                chunk_index INTEGER NOT NULL
                    CHECK (chunk_index >= 0),

                content TEXT NOT NULL,

                token_count INTEGER
                    CHECK (
                        token_count IS NULL
                        OR token_count >= 0
                    ),

                embedding BLOB,

                embedding_model TEXT,

                embedding_dimensions INTEGER
                    CHECK (
                        embedding_dimensions IS NULL
                        OR embedding_dimensions > 0
                    ),

                metadata_json TEXT NOT NULL DEFAULT '{}',

                created_at TEXT NOT NULL,

                FOREIGN KEY (document_id)
                    REFERENCES knowledge_documents(document_id)
                    ON DELETE CASCADE,

                UNIQUE (document_id, chunk_index)
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_document_id
            ON knowledge_chunks(document_id)
            """
        )

        # --------------------------------------------------
        # FTS5 keyword search index
        # --------------------------------------------------

        connection.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks_fts
            USING fts5(
                chunk_id UNINDEXED,
                content,
                tokenize='unicode61'
            )
            """
        )

        # --------------------------------------------------
        # Refresh synchronization triggers
        # --------------------------------------------------
        # DROP + CREATE ensures previously initialized databases
        # receive the latest trigger definitions.
        #
        # Existing FTS5 records are not deleted or modified here.

        connection.execute(
            "DROP TRIGGER IF EXISTS trg_knowledge_chunks_insert"
        )

        connection.execute(
            "DROP TRIGGER IF EXISTS trg_knowledge_chunks_delete"
        )

        connection.execute(
            "DROP TRIGGER IF EXISTS trg_knowledge_chunks_update"
        )

        # --------------------------------------------------
        # Insert trigger
        # --------------------------------------------------

        connection.execute(
            """
            CREATE TRIGGER trg_knowledge_chunks_insert
            AFTER INSERT ON knowledge_chunks
            BEGIN
                INSERT INTO knowledge_chunks_fts (
                    rowid,
                    chunk_id,
                    content
                )
                VALUES (
                    new.rowid,
                    new.chunk_id,
                    new.content
                );
            END
            """
        )

        # --------------------------------------------------
        # Delete trigger
        # --------------------------------------------------

        connection.execute(
            """
            CREATE TRIGGER trg_knowledge_chunks_delete
            AFTER DELETE ON knowledge_chunks
            BEGIN
                DELETE FROM knowledge_chunks_fts
                WHERE rowid = old.rowid;
            END
            """
        )

        # --------------------------------------------------
        # Update trigger
        # --------------------------------------------------

        connection.execute(
            """
            CREATE TRIGGER trg_knowledge_chunks_update
            AFTER UPDATE ON knowledge_chunks
            BEGIN
                DELETE FROM knowledge_chunks_fts
                WHERE rowid = old.rowid;

                INSERT INTO knowledge_chunks_fts (
                    rowid,
                    chunk_id,
                    content
                )
                VALUES (
                    new.rowid,
                    new.chunk_id,
                    new.content
                );
            END
            """
        )
