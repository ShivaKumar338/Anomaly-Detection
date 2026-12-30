
import pytest

from incident_copilot.storage.database import initialize_database
from incident_copilot.storage.knowledge_repository import KnowledgeRepository


@pytest.fixture
def repository(tmp_path):
    database_path = tmp_path / "knowledge_test.db"
    initialize_database(database_path)
    return KnowledgeRepository(database_path)


def make_chunks():
    return [
        {
            "chunk_id": "chunk-1",
            "chunk_index": 0,
            "content": "High CPU utilization troubleshooting",
            "token_count": 5,
            "metadata": {"section": "CPU"},
        },
        {
            "chunk_id": "chunk-2",
            "chunk_index": 1,
            "content": "Check running processes and resource usage",
            "token_count": 7,
            "metadata": {"section": "Diagnostics"},
        },
    ]


def save_sample(repository, **overrides):
    arguments = {
        "document_id": "doc-1",
        "title": "CPU Troubleshooting Guide",
        "source_name": "cpu-guide.md",
        "source_type": "manual",
        "content_hash": "sha256-cpu-guide",
        "chunks": make_chunks(),
        "metadata": {"category": "troubleshooting"},
    }
    arguments.update(overrides)
    return repository.save_document(**arguments)


def test_save_document_and_chunks(repository):
    document = save_sample(repository)

    assert document["document_id"] == "doc-1"
    assert document["title"] == "CPU Troubleshooting Guide"
    assert document["source_type"] == "manual"
    assert document["status"] == "active"
    assert document["chunk_count"] == 2

    chunks = repository.get_chunks("doc-1")

    assert len(chunks) == 2
    assert chunks[0]["content"] == "High CPU utilization troubleshooting"
    assert chunks[0]["metadata"] == {"section": "CPU"}


def test_get_nonexistent_document(repository):
    assert repository.get_document("missing") is None


def test_get_document_by_content_hash(repository):
    save_sample(repository)

    document = repository.get_by_content_hash("sha256-cpu-guide")

    assert document is not None
    assert document["document_id"] == "doc-1"


def test_duplicate_content_returns_existing_document(repository):
    original = save_sample(repository)

    duplicate = save_sample(
        repository,
        document_id="doc-2",
        title="Another CPU Guide",
        source_name="another-guide.md",
    )

    assert duplicate["document_id"] == original["document_id"]
    assert duplicate["chunk_count"] == 2
    assert repository.get_document("doc-2") is None
    assert len(repository.list_documents()) == 1


def test_list_documents_filters_by_status(repository):
    save_sample(repository)
    repository.archive_document("doc-1")

    assert repository.list_documents(status="active") == []
    assert len(repository.list_documents(status="archived")) == 1
    assert len(repository.list_documents(status=None)) == 1


def test_list_documents_filters_by_source_type(repository):
    save_sample(repository)

    assert len(
        repository.list_documents(source_type="manual")
    ) == 1

    assert repository.list_documents(source_type="synthetic") == []


def test_list_documents_pagination(repository):
    save_sample(repository)

    save_sample(
        repository,
        document_id="doc-2",
        content_hash="sha256-memory-guide",
        title="Memory Guide",
        source_name="memory.md",
        chunks=[
            {
                "chunk_id": "chunk-3",
                "chunk_index": 0,
                "content": "Memory pressure troubleshooting",
            }
        ],
    )

    assert len(repository.list_documents(limit=1)) == 1
    assert len(repository.list_documents(limit=10, offset=1)) == 1


def test_archive_document(repository):
    save_sample(repository)

    assert repository.archive_document("doc-1") is True
    assert repository.get_document("doc-1")["status"] == "archived"


def test_archive_nonexistent_document(repository):
    assert repository.archive_document("missing") is False


def test_reject_invalid_source_type(repository):
    with pytest.raises(ValueError, match="source type"):
        save_sample(repository, source_type="unknown")


def test_reject_empty_content_hash(repository):
    with pytest.raises(ValueError, match="content_hash"):
        save_sample(repository, content_hash=" ")


def test_reject_document_without_chunks(repository):
    with pytest.raises(ValueError, match="at least one chunk"):
        save_sample(repository, chunks=[])


def test_reject_duplicate_chunk_ids(repository):
    chunks = make_chunks()
    chunks[1]["chunk_id"] = chunks[0]["chunk_id"]

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        save_sample(repository, chunks=chunks)

    assert repository.get_document("doc-1") is None


def test_reject_duplicate_chunk_indices(repository):
    chunks = make_chunks()
    chunks[1]["chunk_index"] = 0

    with pytest.raises(ValueError, match="Duplicate chunk_index"):
        save_sample(repository, chunks=chunks)

    assert repository.get_document("doc-1") is None


def test_reject_empty_chunk_content(repository):
    chunks = make_chunks()
    chunks[0]["content"] = " "

    with pytest.raises(ValueError, match="Chunk content"):
        save_sample(repository, chunks=chunks)

    assert repository.get_document("doc-1") is None


def test_reject_invalid_pagination(repository):
    with pytest.raises(ValueError):
        repository.list_documents(limit=0)

    with pytest.raises(ValueError):
        repository.list_documents(offset=-1)


def test_reject_invalid_status_filter(repository):
    with pytest.raises(ValueError):
        repository.list_documents(status="deleted")


def test_reject_invalid_source_filter(repository):
    with pytest.raises(ValueError):
        repository.list_documents(source_type="unknown")


def test_failed_insert_rolls_back_document_and_chunks(repository):
    chunks = make_chunks()
    chunks[1]["chunk_id"] = chunks[0]["chunk_id"]

    with pytest.raises(ValueError):
        save_sample(repository, chunks=chunks)

    assert repository.get_document("doc-1") is None
    assert repository.get_chunks("doc-1") == []
