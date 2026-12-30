
import json
import re
from typing import Any

import numpy as np

from incident_copilot.knowledge.embedding_service import EmbeddingService
from incident_copilot.storage.database import get_connection
from incident_copilot.storage.knowledge_repository import KnowledgeRepository


class HybridRetriever:
    """Retrieve knowledge chunks using keyword and semantic search."""

    def __init__(
        self,
        repository: KnowledgeRepository | None = None,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.repository = repository or KnowledgeRepository()
        self.embedding_service = embedding_service or EmbeddingService()

    @staticmethod
    def _validate_search_parameters(
        query: str,
        top_k: int,
        rrf_k: int,
    ) -> None:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer")

        if (
            not isinstance(rrf_k, int)
            or isinstance(rrf_k, bool)
            or rrf_k < 1
        ):
            raise ValueError("rrf_k must be a positive integer")

    @staticmethod
    def _build_fts_query(query: str) -> str:
        """Convert user input into a safe FTS5 query."""
        terms = re.findall(r"\w+", query, flags=re.UNICODE)
        terms = terms[:20]

        if not terms:
            return ""

        return " OR ".join(f'"{term}"' for term in terms)

    @staticmethod
    def _parse_metadata(value: str | None) -> dict[str, Any]:
        if not value:
            return {}

        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except (TypeError, json.JSONDecodeError):
            return {}

    def _keyword_search(
        self,
        query: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        fts_query = self._build_fts_query(query)

        if not fts_query:
            return []

        sql = """
            SELECT
                kc.chunk_id,
                kc.document_id,
                kc.chunk_index,
                kc.content,
                kc.token_count,
                kc.metadata_json AS chunk_metadata,
                kd.title,
                kd.source_name,
                kd.source_type,
                kd.metadata_json AS document_metadata,
                bm25(knowledge_chunks_fts) AS keyword_score
            FROM knowledge_chunks_fts
            JOIN knowledge_chunks AS kc
                ON kc.chunk_id = knowledge_chunks_fts.chunk_id
            JOIN knowledge_documents AS kd
                ON kd.document_id = kc.document_id
            WHERE knowledge_chunks_fts MATCH ?
                AND kd.status = 'active'
            ORDER BY bm25(knowledge_chunks_fts) ASC
            LIMIT ?
        """

        with get_connection(self.repository.database_path) as connection:
            rows = connection.execute(
                sql,
                (fts_query, limit),
            ).fetchall()

        results = []

        for rank, row in enumerate(rows, start=1):
            item = dict(row)
            item["keyword_rank"] = rank

            item["chunk_metadata"] = self._parse_metadata(
                item.pop("chunk_metadata", None)
            )
            item["document_metadata"] = self._parse_metadata(
                item.pop("document_metadata", None)
            )

            results.append(item)

        return results

    def _semantic_search(
        self,
        query: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        query_vector = np.asarray(
            self.embedding_service.embed_text(query),
            dtype=np.float32,
        )

        expected_dimensions = self.embedding_service.dimensions

        if query_vector.ndim != 1:
            raise ValueError("Query embedding must be one-dimensional")

        if query_vector.size != expected_dimensions:
            raise ValueError("Query embedding dimensions do not match model")

        if not np.isfinite(query_vector).all():
            raise ValueError("Query embedding contains non-finite values")

        query_norm = float(np.linalg.norm(query_vector))

        if query_norm == 0:
            raise ValueError("Query embedding cannot be a zero vector")

        query_vector = query_vector / query_norm

        sql = """
            SELECT
                kc.chunk_id,
                kc.document_id,
                kc.chunk_index,
                kc.content,
                kc.token_count,
                kc.embedding,
                kc.embedding_model,
                kc.embedding_dimensions,
                kc.metadata_json AS chunk_metadata,
                kd.title,
                kd.source_name,
                kd.source_type,
                kd.metadata_json AS document_metadata
            FROM knowledge_chunks AS kc
            JOIN knowledge_documents AS kd
                ON kd.document_id = kc.document_id
            WHERE kd.status = 'active'
                AND kc.embedding IS NOT NULL
                AND kc.embedding_model = ?
                AND kc.embedding_dimensions = ?
        """

        with get_connection(self.repository.database_path) as connection:
            rows = connection.execute(
                sql,
                (
                    self.embedding_service.model_name,
                    expected_dimensions,
                ),
            ).fetchall()

        candidates = []

        for row in rows:
            item = dict(row)

            try:
                vector = np.frombuffer(
                    item["embedding"],
                    dtype=np.float32,
                )

                if vector.size != expected_dimensions:
                    continue

                if not np.isfinite(vector).all():
                    continue

                norm = float(np.linalg.norm(vector))

                if norm == 0:
                    continue

                vector = vector / norm
                similarity = float(np.dot(query_vector, vector))

                item["semantic_score"] = similarity
                candidates.append(item)

            except (TypeError, ValueError):
                continue

        candidates.sort(
            key=lambda item: item["semantic_score"],
            reverse=True,
        )

        results = []

        for rank, item in enumerate(candidates[:limit], start=1):
            item.pop("embedding", None)
            item["semantic_rank"] = rank

            item["chunk_metadata"] = self._parse_metadata(
                item.pop("chunk_metadata", None)
            )
            item["document_metadata"] = self._parse_metadata(
                item.pop("document_metadata", None)
            )

            results.append(item)

        return results

    @staticmethod
    def _reciprocal_rank_fusion(
        keyword_results: list[dict[str, Any]],
        semantic_results: list[dict[str, Any]],
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """Merge keyword and semantic rankings using RRF."""
        merged: dict[str, dict[str, Any]] = {}

        for result in keyword_results:
            chunk_id = result["chunk_id"]
            rank = result["keyword_rank"]

            item = merged.setdefault(chunk_id, dict(result))

            item["keyword_rank"] = rank

            if "keyword_score" in result:
                item["keyword_score"] = result["keyword_score"]

            item["rrf_score"] = item.get("rrf_score", 0.0) + (
                1.0 / (rrf_k + rank)
            )

        for result in semantic_results:
            chunk_id = result["chunk_id"]
            rank = result["semantic_rank"]

            item = merged.setdefault(chunk_id, dict(result))

            item["semantic_rank"] = rank

            if "semantic_score" in result:
                item["semantic_score"] = result["semantic_score"]

            item["rrf_score"] = item.get("rrf_score", 0.0) + (
                1.0 / (rrf_k + rank)
            )

        results = list(merged.values())

        results.sort(
            key=lambda item: item["rrf_score"],
            reverse=True,
        )

        for rank, item in enumerate(results, start=1):
            item["retrieval_rank"] = rank

        return results

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant knowledge chunks using hybrid search.

        Knowledge chunks provide explanatory context, not incident evidence.
        """
        self._validate_search_parameters(query, top_k, rrf_k)

        query = query.strip()

        keyword_results = self._keyword_search(query, top_k)
        semantic_results = self._semantic_search(query, top_k)

        combined = self._reciprocal_rank_fusion(
            keyword_results,
            semantic_results,
            rrf_k,
        )

        return combined[:top_k]
