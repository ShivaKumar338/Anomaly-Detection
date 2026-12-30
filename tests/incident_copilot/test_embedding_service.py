
import numpy as np
import pytest

from incident_copilot.knowledge.embedding_service import (
    DEFAULT_DIMENSIONS,
    DEFAULT_MODEL,
    EmbeddingService,
    _load_model,
)


class FakeEmbeddingModel:
    def embed(self, texts, batch_size=8):
        for text in texts:
            vector = np.zeros(DEFAULT_DIMENSIONS, dtype=np.float32)
            vector[0] = len(text)
            vector[1] = 1.0
            yield vector


@pytest.fixture
def service(monkeypatch):
    fake_model = FakeEmbeddingModel()

    monkeypatch.setattr(
        "incident_copilot.knowledge.embedding_service._load_model",
        lambda model_name: fake_model,
    )

    return EmbeddingService()


def test_default_configuration():
    service = EmbeddingService()

    assert service.model_name == DEFAULT_MODEL
    assert service.dimensions == DEFAULT_DIMENSIONS
    assert service.batch_size == 8


def test_model_is_loaded_lazily(monkeypatch):
    calls = []

    def fake_loader(model_name):
        calls.append(model_name)
        return FakeEmbeddingModel()

    monkeypatch.setattr(
        "incident_copilot.knowledge.embedding_service._load_model",
        fake_loader,
    )

    service = EmbeddingService()

    assert calls == []

    _ = service.model

    assert calls == [DEFAULT_MODEL]

    _ = service.model

    assert calls == [DEFAULT_MODEL]


def test_generates_single_embedding(service):
    embedding = service.embed_text("High CPU utilization")

    assert len(embedding) == DEFAULT_DIMENSIONS
    assert all(isinstance(value, float) for value in embedding)


def test_generates_multiple_embeddings(service):
    embeddings = service.embed_texts([
        "High CPU utilization",
        "Memory pressure",
        "Network latency",
    ])

    assert len(embeddings) == 3

    for embedding in embeddings:
        assert len(embedding) == DEFAULT_DIMENSIONS


def test_embeddings_are_normalized(service):
    embedding = np.asarray(
        service.embed_text("CPU utilization"),
        dtype=np.float32,
    )

    assert np.linalg.norm(embedding) == pytest.approx(1.0, abs=1e-5)


def test_empty_input_returns_empty_list(service):
    assert service.embed_texts([]) == []


@pytest.mark.parametrize("text", ["", "   ", None])
def test_rejects_invalid_text(service, text):
    with pytest.raises(ValueError, match="non-empty"):
        service.embed_texts([text])


def test_rejects_invalid_model_name():
    with pytest.raises(ValueError, match="model_name"):
        EmbeddingService(model_name=" ")


def test_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="dimensions"):
        EmbeddingService(dimensions=0)


def test_rejects_invalid_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        EmbeddingService(batch_size=0)


def test_processes_batches(service):
    service.batch_size = 2

    embeddings = service.embed_texts([
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
    ])

    assert len(embeddings) == 5


def test_rejects_wrong_embedding_dimensions(monkeypatch):
    class WrongDimensionModel:
        def embed(self, texts, batch_size=8):
            for _ in texts:
                yield np.ones(10, dtype=np.float32)

    monkeypatch.setattr(
        "incident_copilot.knowledge.embedding_service._load_model",
        lambda model_name: WrongDimensionModel(),
    )

    service = EmbeddingService()

    with pytest.raises(ValueError, match="dimensions"):
        service.embed_text("CPU utilization")


def test_rejects_non_finite_embedding(monkeypatch):
    class InvalidModel:
        def embed(self, texts, batch_size=8):
            for _ in texts:
                vector = np.ones(DEFAULT_DIMENSIONS, dtype=np.float32)
                vector[0] = np.nan
                yield vector

    monkeypatch.setattr(
        "incident_copilot.knowledge.embedding_service._load_model",
        lambda model_name: InvalidModel(),
    )

    service = EmbeddingService()

    with pytest.raises(ValueError, match="non-finite"):
        service.embed_text("CPU utilization")


def test_rejects_zero_magnitude_embedding(monkeypatch):
    class ZeroModel:
        def embed(self, texts, batch_size=8):
            for _ in texts:
                yield np.zeros(DEFAULT_DIMENSIONS, dtype=np.float32)

    monkeypatch.setattr(
        "incident_copilot.knowledge.embedding_service._load_model",
        lambda model_name: ZeroModel(),
    )

    service = EmbeddingService()

    with pytest.raises(ValueError, match="zero magnitude"):
        service.embed_text("CPU utilization")


def test_cached_loader_returns_same_instance(monkeypatch):
    _load_model.cache_clear()

    class LoaderModel:
        pass

    instances = []

    def fake_constructor(*args, **kwargs):
        model = LoaderModel()
        instances.append(model)
        return model

    monkeypatch.setattr(
        "incident_copilot.knowledge.embedding_service.TextEmbedding",
        fake_constructor,
    )

    first = _load_model("test-model")
    second = _load_model("test-model")

    assert first is second
    assert len(instances) == 1

    _load_model.cache_clear()
