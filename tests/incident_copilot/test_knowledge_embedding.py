
import numpy as np
import pytest

from incident_copilot.knowledge.embedding_service import (
    DEFAULT_DIMENSIONS,
    DEFAULT_MODEL,
)
from incident_copilot.services.knowledge_embedding import (
    KnowledgeEmbeddingService,
)
from incident_copilot.storage.database import initialize_database
from incident_copilot.storage.knowledge_repository import KnowledgeRepository


class FakeEmbeddingService:
    model_name = DEFAULT_MODEL
    dimensions = DEFAULT_DIMENSIONS

    def __init__(self):
        self.calls = []

    def embed_texts(self, texts):
        self.calls.append(list(texts))

        vectors = []

        for index, _ in enumerate(texts):
            vector = np.zeros(self.dimensions, dtype=np.float32)
            vector[index % self.dimensions] = 1.0
            vectors.append(vector.tolist())

        return vectors


@pytest.fixture
def setup(tmp_path):
    database_path = tmp_path / "embedding_test.db"
    initialize_database(database_path)

    repository = KnowledgeRepository(database_path)

    document = repository.save_document(
        document_id="doc-test-001",
        title="CPU Troubleshooting",
        source_name="cpu.md",
        source_type="manual",
        content_hash="test-hash-001",
        chunks=[
            {
                "chunk_id": f"chunk-{index}",
                "chunk_index": index,
                "content": f"CPU troubleshooting information {index}",
                "token_count": 4,
                "metadata": {},
            }
            for index in range(5)
        ],
    )

    embedding_service = FakeEmbeddingService()

    service = KnowledgeEmbeddingService(
        repository,
        embedding_service,
        batch_size=2,
    )

    return repository, document, embedding_service, service


def test_generates_and_persists_embeddings(setup):
    repository, document, _, service = setup

    result = service.embed_document(document["document_id"])

    assert result["total_chunks"] == 5
    assert result["embedded_chunks"] == 5
    assert result["skipped_chunks"] == 0

    chunks = repository.get_chunks(document["document_id"])

    for chunk in chunks:
        assert chunk["embedding"] is not None
        assert chunk["embedding_model"] == DEFAULT_MODEL
        assert chunk["embedding_dimensions"] == DEFAULT_DIMENSIONS

        vector = np.frombuffer(
            chunk["embedding"],
            dtype=np.float32,
        )

        assert vector.shape == (DEFAULT_DIMENSIONS,)


def test_processes_chunks_in_batches(setup):
    _, document, embedding_service, service = setup

    service.embed_document(document["document_id"])

    assert [len(batch) for batch in embedding_service.calls] == [2, 2, 1]


def test_skips_existing_embeddings(setup):
    _, document, embedding_service, service = setup

    first = service.embed_document(document["document_id"])
    second = service.embed_document(document["document_id"])

    assert first["embedded_chunks"] == 5
    assert second["embedded_chunks"] == 0
    assert second["skipped_chunks"] == 5
    assert len(embedding_service.calls) == 3


def test_force_regenerates_embeddings(setup):
    _, document, embedding_service, service = setup

    service.embed_document(document["document_id"])

    result = service.embed_document(
        document["document_id"],
        force=True,
    )

    assert result["embedded_chunks"] == 5
    assert result["skipped_chunks"] == 0
    assert len(embedding_service.calls) == 6


def test_regenerates_when_model_changes(setup):
    repository, document, _, service = setup

    service.embed_document(document["document_id"])

    class DifferentModel(FakeEmbeddingService):
        model_name = "different-model"

    replacement = DifferentModel()

    replacement_service = KnowledgeEmbeddingService(
        repository,
        replacement,
        batch_size=2,
    )

    result = replacement_service.embed_document(
        document["document_id"]
    )

    assert result["embedded_chunks"] == 5
    assert result["skipped_chunks"] == 0

    chunks = repository.get_chunks(document["document_id"])

    assert all(
        chunk["embedding_model"] == "different-model"
        for chunk in chunks
    )


def test_rejects_empty_document_id(setup):
    _, _, _, service = setup

    with pytest.raises(ValueError, match="document_id"):
        service.embed_document(" ")


def test_rejects_missing_document(setup):
    _, _, _, service = setup

    with pytest.raises(ValueError, match="No knowledge chunks"):
        service.embed_document("missing-document")


def test_rejects_invalid_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        KnowledgeEmbeddingService(batch_size=0)


def test_rejects_wrong_embedding_dimensions(setup):
    repository, document, _, _ = setup

    class WrongDimensionService(FakeEmbeddingService):
        dimensions = DEFAULT_DIMENSIONS

        def embed_texts(self, texts):
            return [[0.1, 0.2, 0.3] for _ in texts]

    service = KnowledgeEmbeddingService(
        repository,
        WrongDimensionService(),
    )

    with pytest.raises(ValueError, match="dimensions"):
        service.embed_document(document["document_id"])


def test_rejects_non_finite_embeddings(setup):
    repository, document, _, _ = setup

    class InvalidEmbeddingService(FakeEmbeddingService):
        def embed_texts(self, texts):
            return [
                [float("nan")] + [0.0] * (self.dimensions - 1)
                for _ in texts
            ]

    service = KnowledgeEmbeddingService(
        repository,
        InvalidEmbeddingService(),
    )

    with pytest.raises(ValueError, match="non-finite"):
        service.embed_document(document["document_id"])


def test_rejects_embedding_count_mismatch(setup):
    repository, document, _, _ = setup

    class IncompleteEmbeddingService(FakeEmbeddingService):
        def embed_texts(self, texts):
            return []

    service = KnowledgeEmbeddingService(
        repository,
        IncompleteEmbeddingService(),
    )

    with pytest.raises(RuntimeError, match="count"):
        service.embed_document(document["document_id"])


def test_repository_rejects_invalid_embedding_data(setup):
    repository, _, _, _ = setup

    with pytest.raises(ValueError, match="bytes"):
        repository.save_chunk_embedding(
            chunk_id="chunk-0",
            embedding=[],
            embedding_model=DEFAULT_MODEL,
            embedding_dimensions=DEFAULT_DIMENSIONS,
        )


def test_repository_returns_false_for_missing_chunk(setup):
    repository, _, _, _ = setup

    result = repository.save_chunk_embedding(
        chunk_id="missing-chunk",
        embedding=np.ones(DEFAULT_DIMENSIONS, dtype=np.float32).tobytes(),
        embedding_model=DEFAULT_MODEL,
        embedding_dimensions=DEFAULT_DIMENSIONS,
    )

    assert result is False
