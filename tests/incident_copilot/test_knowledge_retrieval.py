
import uuid

import numpy as np
import pytest

from incident_copilot.knowledge.retriever import HybridRetriever
from incident_copilot.storage.knowledge_repository import KnowledgeRepository


class FakeEmbeddingService:
    model_name = "test-model"
    dimensions = 3

    def __init__(self, vector=None):
        self.vector = vector or [1.0, 0.0, 0.0]
        self.calls = []

    def embed_text(self, text):
        self.calls.append(text)
        return self.vector


@pytest.fixture
def repository(tmp_path):
    database_path = tmp_path / "retrieval.db"

    from incident_copilot.storage.database import initialize_database

    initialize_database(database_path)

    return KnowledgeRepository(database_path)


def add_document(repository, title, content, *, source_type="synthetic"):
    document_id = str(uuid.uuid4())

    chunks = [
        {
            "chunk_id": str(uuid.uuid4()),
            "chunk_index": 0,
            "content": content,
            "token_count": len(content.split()),
            "metadata": {},
        }
    ]

    return repository.save_document(
        document_id=document_id,
        title=title,
        source_name=f"{title}.txt",
        source_type=source_type,
        content_hash=str(uuid.uuid4()),
        chunks=chunks,
    )


def save_embedding(repository, document, vector):
    chunks = repository.get_chunks(document["document_id"])
    vector_bytes = np.asarray(vector, dtype=np.float32).tobytes()

    assert repository.save_chunk_embedding(
        chunk_id=chunks[0]["chunk_id"],
        embedding=vector_bytes,
        embedding_model="test-model",
        embedding_dimensions=3,
    )


def test_keyword_search_returns_matching_chunks(repository):
    document = add_document(
        repository,
        "CPU Troubleshooting",
        "High CPU utilization can indicate excessive process activity.",
    )

    retriever = HybridRetriever(
        repository=repository,
        embedding_service=FakeEmbeddingService(),
    )

    results = retriever._keyword_search("CPU utilization", 5)

    assert len(results) == 1
    assert results[0]["document_id"] == document["document_id"]
    assert results[0]["keyword_rank"] == 1
    assert results[0]["source_type"] == "synthetic"


def test_keyword_search_returns_empty_for_unmatched_query(repository):
    add_document(
        repository,
        "CPU Troubleshooting",
        "High CPU utilization can indicate excessive process activity.",
    )

    retriever = HybridRetriever(
        repository=repository,
        embedding_service=FakeEmbeddingService(),
    )

    assert retriever._keyword_search("database migration", 5) == []


def test_keyword_search_handles_fts_special_characters(repository):
    add_document(
        repository,
        "Network Troubleshooting",
        "TCP timeout errors may indicate network connectivity problems.",
    )

    retriever = HybridRetriever(
        repository=repository,
        embedding_service=FakeEmbeddingService(),
    )

    results = retriever._keyword_search(
        'TCP "timeout" OR (network)',
        5,
    )

    assert len(results) == 1


def test_keyword_search_ignores_archived_documents(repository):
    document = add_document(
        repository,
        "Archived CPU Guide",
        "CPU utilization troubleshooting and performance analysis.",
    )

    repository.archive_document(document["document_id"])

    retriever = HybridRetriever(
        repository=repository,
        embedding_service=FakeEmbeddingService(),
    )

    assert retriever._keyword_search("CPU utilization", 5) == []


def test_semantic_search_returns_similar_chunks(repository):
    document = add_document(
        repository,
        "CPU Troubleshooting",
        "Investigate excessive processor utilization and busy processes.",
    )

    save_embedding(repository, document, [1.0, 0.0, 0.0])

    embedding_service = FakeEmbeddingService([1.0, 0.0, 0.0])

    retriever = HybridRetriever(
        repository=repository,
        embedding_service=embedding_service,
    )

    results = retriever._semantic_search("CPU performance issue", 5)

    assert len(results) == 1
    assert results[0]["document_id"] == document["document_id"]
    assert results[0]["semantic_rank"] == 1
    assert results[0]["semantic_score"] == pytest.approx(1.0)
    assert "embedding" not in results[0]


def test_semantic_search_ignores_archived_documents(repository):
    document = add_document(
        repository,
        "Archived CPU Guide",
        "CPU performance troubleshooting.",
    )

    save_embedding(repository, document, [1.0, 0.0, 0.0])
    repository.archive_document(document["document_id"])

    retriever = HybridRetriever(
        repository=repository,
        embedding_service=FakeEmbeddingService(),
    )

    assert retriever._semantic_search("CPU performance", 5) == []


def test_semantic_search_ignores_wrong_embedding_model(repository):
    document = add_document(
        repository,
        "CPU Guide",
        "CPU performance troubleshooting.",
    )

    chunks = repository.get_chunks(document["document_id"])

    repository.save_chunk_embedding(
        chunk_id=chunks[0]["chunk_id"],
        embedding=np.asarray(
            [1.0, 0.0, 0.0],
            dtype=np.float32,
        ).tobytes(),
        embedding_model="different-model",
        embedding_dimensions=3,
    )

    retriever = HybridRetriever(
        repository=repository,
        embedding_service=FakeEmbeddingService(),
    )

    assert retriever._semantic_search("CPU performance", 5) == []


def test_semantic_search_rejects_wrong_query_dimensions(repository):
    retriever = HybridRetriever(
        repository=repository,
        embedding_service=FakeEmbeddingService([1.0, 0.0]),
    )

    with pytest.raises(ValueError, match="dimensions"):
        retriever._semantic_search("CPU issue", 5)


def test_semantic_search_rejects_non_finite_query_vector(repository):
    retriever = HybridRetriever(
        repository=repository,
        embedding_service=FakeEmbeddingService(
            [float("nan"), 0.0, 0.0]
        ),
    )

    with pytest.raises(ValueError, match="non-finite"):
        retriever._semantic_search("CPU issue", 5)


def test_semantic_search_rejects_zero_query_vector(repository):
    retriever = HybridRetriever(
        repository=repository,
        embedding_service=FakeEmbeddingService([0.0, 0.0, 0.0]),
    )

    with pytest.raises(ValueError, match="zero vector"):
        retriever._semantic_search("CPU issue", 5)


def test_rrf_combines_keyword_and_semantic_results():
    keyword_results = [
        {
            "chunk_id": "chunk-a",
            "keyword_rank": 1,
            "keyword_score": -1.2,
            "content": "CPU issue",
        },
        {
            "chunk_id": "chunk-b",
            "keyword_rank": 2,
            "keyword_score": -0.8,
            "content": "Memory issue",
        },
    ]

    semantic_results = [
        {
            "chunk_id": "chunk-b",
            "semantic_rank": 1,
            "semantic_score": 0.95,
            "content": "Memory issue",
        },
        {
            "chunk_id": "chunk-c",
            "semantic_rank": 2,
            "semantic_score": 0.82,
            "content": "Network issue",
        },
    ]

    results = HybridRetriever._reciprocal_rank_fusion(
        keyword_results,
        semantic_results,
        rrf_k=60,
    )

    assert len(results) == 3
    assert results[0]["chunk_id"] == "chunk-b"
    assert results[0]["retrieval_rank"] == 1
    assert results[0]["keyword_rank"] == 2
    assert results[0]["semantic_rank"] == 1


def test_rrf_preserves_results_from_both_search_methods():
    keyword_results = [
        {"chunk_id": "keyword-only", "keyword_rank": 1}
    ]

    semantic_results = [
        {"chunk_id": "semantic-only", "semantic_rank": 1}
    ]

    results = HybridRetriever._reciprocal_rank_fusion(
        keyword_results,
        semantic_results,
    )

    assert {item["chunk_id"] for item in results} == {
        "keyword-only",
        "semantic-only",
    }


def test_retrieve_returns_hybrid_results(repository):
    document = add_document(
        repository,
        "CPU Guide",
        "CPU utilization troubleshooting and performance analysis.",
    )

    save_embedding(repository, document, [1.0, 0.0, 0.0])

    retriever = HybridRetriever(
        repository=repository,
        embedding_service=FakeEmbeddingService(),
    )

    results = retriever.retrieve("CPU utilization", top_k=3)

    assert len(results) == 1
    assert results[0]["document_id"] == document["document_id"]
    assert results[0]["retrieval_rank"] == 1
    assert results[0]["rrf_score"] > 0


def test_retrieve_limits_results_to_top_k(repository):
    for index in range(4):
        document = add_document(
            repository,
            f"CPU Guide {index}",
            f"CPU utilization troubleshooting guide number {index}.",
        )
        save_embedding(repository, document, [1.0, 0.0, 0.0])

    retriever = HybridRetriever(
        repository=repository,
        embedding_service=FakeEmbeddingService(),
    )

    results = retriever.retrieve("CPU utilization", top_k=2)

    assert len(results) <= 2


@pytest.mark.parametrize(
    ("query", "top_k", "rrf_k"),
    [
        ("", 5, 60),
        ("   ", 5, 60),
        ("CPU issue", 0, 60),
        ("CPU issue", -1, 60),
        ("CPU issue", 5, 0),
        ("CPU issue", 5, -1),
        ("CPU issue", True, 60),
        ("CPU issue", 5, True),
    ],
)
def test_retrieve_rejects_invalid_parameters(
    repository,
    query,
    top_k,
    rrf_k,
):
    retriever = HybridRetriever(
        repository=repository,
        embedding_service=FakeEmbeddingService(),
    )

    with pytest.raises(ValueError):
        retriever.retrieve(
            query,
            top_k=top_k,
            rrf_k=rrf_k,
        )
