
from collections.abc import Iterable
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_DIMENSIONS = 384
DEFAULT_BATCH_SIZE = 8


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> TextEmbedding:
    """Load and cache a single embedding model instance."""

    return TextEmbedding(
        model_name=model_name,
        threads=2,
    )


class EmbeddingService:
    """Generate normalized local text embeddings using FastEmbed."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        dimensions: int = DEFAULT_DIMENSIONS,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        if not model_name or not model_name.strip():
            raise ValueError("model_name cannot be empty")

        if dimensions < 1:
            raise ValueError("dimensions must be positive")

        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        self.model_name = model_name
        self.dimensions = dimensions
        self.batch_size = batch_size
        self._model: TextEmbedding | None = None

    @property
    def model(self) -> TextEmbedding:
        """Load the model only when first needed."""

        if self._model is None:
            self._model = _load_model(self.model_name)

        return self._model

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for one text."""

        vectors = self.embed_texts([text])

        return vectors[0]

    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        """Generate embeddings in memory-conscious batches."""

        text_list = list(texts)

        if not text_list:
            return []

        for index, text in enumerate(text_list):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Text at index {index} must be a non-empty string"
                )

        embeddings: list[list[float]] = []

        for start in range(0, len(text_list), self.batch_size):
            batch = text_list[start : start + self.batch_size]

            generated = self.model.embed(
                batch,
                batch_size=self.batch_size,
            )

            for vector in generated:
                embedding = np.asarray(vector, dtype=np.float32)

                if embedding.ndim != 1:
                    raise ValueError("Embedding must be one-dimensional")

                if embedding.shape[0] != self.dimensions:
                    raise ValueError(
                        f"Expected {self.dimensions} dimensions, "
                        f"received {embedding.shape[0]}"
                    )

                if not np.isfinite(embedding).all():
                    raise ValueError("Embedding contains non-finite values")

                norm = float(np.linalg.norm(embedding))

                if norm == 0:
                    raise ValueError("Embedding cannot have zero magnitude")

                normalized = embedding / norm
                embeddings.append(normalized.tolist())

        if len(embeddings) != len(text_list):
            raise RuntimeError("Embedding count does not match input count")

        return embeddings
