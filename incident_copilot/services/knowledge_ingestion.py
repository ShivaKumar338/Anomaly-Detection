
import hashlib
import uuid
from typing import Any

from incident_copilot.knowledge.chunker import chunk_text
from incident_copilot.knowledge.text_processor import clean_text
from incident_copilot.storage.knowledge_repository import KnowledgeRepository


class KnowledgeIngestionService:
    """Validate, process, and persist knowledge documents."""

    ALLOWED_SOURCE_TYPES = frozenset({"synthetic", "uploaded", "manual"})

    def __init__(
        self,
        repository: KnowledgeRepository | None = None,
        *,
        chunk_size: int = 250,
        overlap: int = 40,
    ):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "overlap must be non-negative and smaller than chunk_size"
            )

        self.repository = repository or KnowledgeRepository()
        self.chunk_size = chunk_size
        self.overlap = overlap

    def ingest_text(
        self,
        *,
        title: str,
        source_name: str,
        content: str,
        source_type: str = "manual",
        source_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ingest a text document and return its persisted metadata."""

        self._validate_document_details(
            title=title,
            source_name=source_name,
            source_type=source_type,
            metadata=metadata,
        )

        cleaned_content = clean_text(content)

        content_hash = hashlib.sha256(
            cleaned_content.encode("utf-8")
        ).hexdigest()

        existing = self.repository.get_by_content_hash(content_hash)

        if existing is not None:
            return {
                **existing,
                "duplicate": True,
            }

        document_id = str(uuid.uuid4())

        text_chunks = chunk_text(
            cleaned_content,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )

        chunks = [
            {
                "chunk_id": str(
                    uuid.uuid5(
                        uuid.UUID(document_id),
                        str(index),
                    )
                ),
                "chunk_index": index,
                "content": chunk,
                "token_count": len(chunk.split()),
                "metadata": {
                    "chunking_strategy": "word_based",
                    "chunk_size": self.chunk_size,
                    "overlap": self.overlap,
                },
            }
            for index, chunk in enumerate(text_chunks)
        ]

        document = self.repository.save_document(
            document_id=document_id,
            title=title.strip(),
            source_name=source_name.strip(),
            source_type=source_type,
            source_path=source_path,
            content_hash=content_hash,
            chunks=chunks,
            metadata=metadata,
        )

        return {
            **document,
            "duplicate": document["document_id"] != document_id,
        }

    @staticmethod
    def _validate_document_details(
        *,
        title: str,
        source_name: str,
        source_type: str,
        metadata: dict[str, Any] | None,
    ) -> None:
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Document title cannot be empty")

        if not isinstance(source_name, str) or not source_name.strip():
            raise ValueError("Source name cannot be empty")

        if source_type not in KnowledgeIngestionService.ALLOWED_SOURCE_TYPES:
            raise ValueError("Unsupported knowledge source type")

        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("Document metadata must be a dictionary")
