
import numpy as np

from incident_copilot.knowledge.embedding_service import EmbeddingService
from incident_copilot.storage.knowledge_repository import KnowledgeRepository


class KnowledgeEmbeddingService:
    """Generate and persist embeddings for knowledge documents."""

    def __init__(
        self,
        repository: KnowledgeRepository | None = None,
        embedding_service: EmbeddingService | None = None,
        *,
        batch_size: int = 8,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        self.repository = repository or KnowledgeRepository()
        self.embedding_service = embedding_service or EmbeddingService(
            batch_size=batch_size
        )
        self.batch_size = batch_size

    def embed_document(
        self,
        document_id: str,
        *,
        force: bool = False,
    ) -> dict:
        """Generate and persist embeddings for one document."""

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id cannot be empty")

        chunks = self.repository.get_chunks(document_id)

        if not chunks:
            raise ValueError(
                f"No knowledge chunks found for document: {document_id}"
            )

        model_name = self.embedding_service.model_name
        dimensions = self.embedding_service.dimensions

        pending_chunks = []

        for chunk in chunks:
            already_embedded = (
                chunk["embedding"] is not None
                and chunk["embedding_model"] == model_name
                and chunk["embedding_dimensions"] == dimensions
            )

            if force or not already_embedded:
                pending_chunks.append(chunk)

        processed = 0

        for start in range(0, len(pending_chunks), self.batch_size):
            batch = pending_chunks[start : start + self.batch_size]
            texts = [chunk["content"] for chunk in batch]

            vectors = self.embedding_service.embed_texts(texts)

            if len(vectors) != len(batch):
                raise RuntimeError(
                    "Embedding count does not match chunk count"
                )

            for chunk, vector in zip(batch, vectors):
                array = np.asarray(vector, dtype=np.float32)

                if array.ndim != 1 or array.shape[0] != dimensions:
                    raise ValueError(
                        f"Expected embedding dimensions: {dimensions}"
                    )

                if not np.isfinite(array).all():
                    raise ValueError(
                        "Embedding contains non-finite values"
                    )

                embedding_blob = array.tobytes()

                saved = self.repository.save_chunk_embedding(
                    chunk_id=chunk["chunk_id"],
                    embedding=embedding_blob,
                    embedding_model=model_name,
                    embedding_dimensions=dimensions,
                )

                if not saved:
                    raise RuntimeError(
                        f"Failed to save embedding for chunk "
                        f"{chunk['chunk_id']}"
                    )

                processed += 1

        return {
            "document_id": document_id,
            "total_chunks": len(chunks),
            "embedded_chunks": processed,
            "skipped_chunks": len(chunks) - processed,
            "embedding_model": model_name,
            "embedding_dimensions": dimensions,
        }
