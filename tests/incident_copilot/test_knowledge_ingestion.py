
import pytest

from incident_copilot.services.knowledge_ingestion import KnowledgeIngestionService
from incident_copilot.storage.database import initialize_database
from incident_copilot.storage.knowledge_repository import KnowledgeRepository


@pytest.fixture
def ingestion_service(tmp_path):
    database_path = tmp_path / "knowledge_test.db"
    initialize_database(database_path)

    repository = KnowledgeRepository(database_path)

    return KnowledgeIngestionService(
        repository,
        chunk_size=10,
        overlap=2,
    )


def test_ingests_and_persists_document(ingestion_service):
    result = ingestion_service.ingest_text(
        title="CPU Troubleshooting",
        source_name="cpu_runbook.md",
        content="High CPU utilization can indicate resource contention.",
        source_type="manual",
    )

    assert result["title"] == "CPU Troubleshooting"
    assert result["source_name"] == "cpu_runbook.md"
    assert result["source_type"] == "manual"
    assert result["status"] == "active"
    assert result["chunk_count"] >= 1
    assert result["duplicate"] is False
    assert result["content_hash"]


def test_cleans_content_before_persistence(ingestion_service):
    result = ingestion_service.ingest_text(
        title="Clean Text",
        source_name="clean.txt",
        content="  CPU   utilization\r\n\r\n\r\nis high.  ",
    )

    chunks = ingestion_service.repository.get_chunks(
        result["document_id"]
    )

    combined_content = " ".join(
        chunk["content"] for chunk in chunks
    )

    assert "\r" not in combined_content
    assert "\x00" not in combined_content
    assert "CPU utilization" in combined_content


def test_duplicate_content_is_not_inserted_twice(ingestion_service):
    first = ingestion_service.ingest_text(
        title="Original",
        source_name="original.txt",
        content="Service crashes may be caused by memory pressure.",
    )

    second = ingestion_service.ingest_text(
        title="Different title",
        source_name="different.txt",
        content="Service crashes may be caused by memory pressure.",
    )

    assert first["document_id"] == second["document_id"]
    assert first["content_hash"] == second["content_hash"]
    assert first["duplicate"] is False
    assert second["duplicate"] is True

    documents = ingestion_service.repository.list_documents()

    assert len(documents) == 1


def test_normalized_equivalent_content_is_duplicate(ingestion_service):
    first = ingestion_service.ingest_text(
        title="First",
        source_name="first.txt",
        content="High CPU utilization",
    )

    second = ingestion_service.ingest_text(
        title="Second",
        source_name="second.txt",
        content="  High   CPU utilization  ",
    )

    assert first["content_hash"] == second["content_hash"]
    assert second["duplicate"] is True


def test_different_content_creates_different_documents(ingestion_service):
    first = ingestion_service.ingest_text(
        title="CPU",
        source_name="cpu.txt",
        content="High CPU utilization.",
    )

    second = ingestion_service.ingest_text(
        title="Memory",
        source_name="memory.txt",
        content="Memory pressure is increasing.",
    )

    assert first["document_id"] != second["document_id"]
    assert first["content_hash"] != second["content_hash"]


def test_chunk_indices_are_sequential(ingestion_service):
    result = ingestion_service.ingest_text(
        title="Long Document",
        source_name="long.txt",
        content=" ".join(f"word{i}" for i in range(35)),
    )

    chunks = ingestion_service.repository.get_chunks(
        result["document_id"]
    )

    assert len(chunks) > 1
    assert [chunk["chunk_index"] for chunk in chunks] == list(
        range(len(chunks))
    )


def test_chunk_ids_are_unique(ingestion_service):
    result = ingestion_service.ingest_text(
        title="Long Document",
        source_name="long.txt",
        content=" ".join(f"word{i}" for i in range(35)),
    )

    chunks = ingestion_service.repository.get_chunks(
        result["document_id"]
    )

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_chunk_metadata_is_persisted(ingestion_service):
    result = ingestion_service.ingest_text(
        title="Metadata Test",
        source_name="metadata.txt",
        content="CPU usage is high.",
    )

    chunks = ingestion_service.repository.get_chunks(
        result["document_id"]
    )

    assert chunks[0]["metadata"] == {
        "chunking_strategy": "word_based",
        "chunk_size": 10,
        "overlap": 2,
    }


def test_document_metadata_is_persisted(ingestion_service):
    result = ingestion_service.ingest_text(
        title="Metadata Test",
        source_name="metadata.txt",
        content="CPU usage is high.",
        metadata={"category": "infrastructure", "version": 1},
    )

    assert result["metadata"] == {
        "category": "infrastructure",
        "version": 1,
    }


def test_source_path_is_persisted(ingestion_service):
    result = ingestion_service.ingest_text(
        title="Uploaded Document",
        source_name="runbook.md",
        content="Investigate network latency.",
        source_type="uploaded",
        source_path="/documents/runbook.md",
    )

    assert result["source_path"] == "/documents/runbook.md"


@pytest.mark.parametrize(
    "source_type",
    ["synthetic", "uploaded", "manual"],
)
def test_accepts_supported_source_types(ingestion_service, source_type):
    result = ingestion_service.ingest_text(
        title="Valid Source",
        source_name="source.txt",
        content=f"Example content for {source_type}.",
        source_type=source_type,
    )

    assert result["source_type"] == source_type


def test_rejects_unsupported_source_type(ingestion_service):
    with pytest.raises(ValueError, match="Unsupported"):
        ingestion_service.ingest_text(
            title="Invalid Source",
            source_name="invalid.txt",
            content="Example content.",
            source_type="external",
        )


@pytest.mark.parametrize("title", ["", "   ", None])
def test_rejects_invalid_title(ingestion_service, title):
    with pytest.raises(ValueError, match="title"):
        ingestion_service.ingest_text(
            title=title,
            source_name="source.txt",
            content="Example content.",
        )


@pytest.mark.parametrize("source_name", ["", "   ", None])
def test_rejects_invalid_source_name(ingestion_service, source_name):
    with pytest.raises(ValueError, match="Source name"):
        ingestion_service.ingest_text(
            title="Valid Title",
            source_name=source_name,
            content="Example content.",
        )


def test_rejects_non_dictionary_metadata(ingestion_service):
    with pytest.raises(TypeError, match="metadata"):
        ingestion_service.ingest_text(
            title="Metadata",
            source_name="metadata.txt",
            content="Example content.",
            metadata=["invalid"],
        )


def test_rejects_non_string_content(ingestion_service):
    with pytest.raises(TypeError, match="string"):
        ingestion_service.ingest_text(
            title="Invalid Content",
            source_name="invalid.txt",
            content=123,
        )


def test_rejects_empty_content(ingestion_service):
    with pytest.raises(ValueError, match="empty"):
        ingestion_service.ingest_text(
            title="Empty",
            source_name="empty.txt",
            content="   \n\n  ",
        )


def test_rejects_invalid_chunk_size():
    with pytest.raises(ValueError, match="chunk_size"):
        KnowledgeIngestionService(chunk_size=0, overlap=0)


def test_rejects_invalid_overlap():
    with pytest.raises(ValueError, match="overlap"):
        KnowledgeIngestionService(chunk_size=10, overlap=10)


def test_accepts_zero_overlap():
    service = KnowledgeIngestionService(
        chunk_size=10,
        overlap=0,
    )

    assert service.overlap == 0
