
import pytest

from incident_copilot.knowledge.benchmark import (
    BENCHMARK_CASES,
    run_benchmark,
)
from incident_copilot.storage.database import initialize_database
from incident_copilot.storage.knowledge_repository import KnowledgeRepository


class FakeBenchmarkEmbeddingService:
    model_name = "benchmark-test-model"
    dimensions = 3

    def embed_texts(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_text(self, text):
        return [1.0, 0.0, 0.0]


@pytest.fixture
def repository(tmp_path):
    database_path = tmp_path / "benchmark.db"
    initialize_database(database_path)
    return KnowledgeRepository(database_path)


@pytest.fixture
def embedding_service():
    return FakeBenchmarkEmbeddingService()


def test_benchmark_evaluates_all_cases(repository, embedding_service):
    report = run_benchmark(
        repository,
        embedding_service,
        top_k=5,
    )

    assert report["case_count"] == len(BENCHMARK_CASES)
    assert report["case_count"] == 7
    assert len(report["cases"]) == 7


def test_benchmark_uses_actual_persisted_chunk_ids(
    repository,
    embedding_service,
):
    report = run_benchmark(
        repository,
        embedding_service,
    )

    for result in report["cases"]:
        assert result["ranked_chunk_ids"]
        assert result["relevant_chunk_ids"]

        assert all(
            isinstance(chunk_id, str) and chunk_id
            for chunk_id in result["ranked_chunk_ids"]
        )

        assert all(
            isinstance(chunk_id, str) and chunk_id
            for chunk_id in result["relevant_chunk_ids"]
        )


def test_benchmark_returns_expected_metrics(
    repository,
    embedding_service,
):
    report = run_benchmark(
        repository,
        embedding_service,
        top_k=3,
    )

    expected_metrics = {
        "precision@3",
        "recall@3",
        "mrr",
        "ndcg@3",
    }

    assert set(report["macro_average"]) == expected_metrics

    for metric in report["macro_average"].values():
        assert 0.0 <= metric <= 1.0


def test_benchmark_returns_metrics_for_every_case(
    repository,
    embedding_service,
):
    report = run_benchmark(
        repository,
        embedding_service,
        top_k=5,
    )

    expected_metrics = {
        "precision@5",
        "recall@5",
        "mrr",
        "ndcg@5",
    }

    for result in report["cases"]:
        assert set(result["metrics"]) == expected_metrics


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "5"])
def test_benchmark_rejects_invalid_top_k(
    repository,
    embedding_service,
    top_k,
):
    with pytest.raises(ValueError, match="top_k"):
        run_benchmark(
            repository,
            embedding_service,
            top_k=top_k,
        )
