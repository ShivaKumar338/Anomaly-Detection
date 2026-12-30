
import pytest

from incident_copilot.knowledge import self_rag
from incident_copilot.knowledge.self_rag import (
    ChunkRelevanceGrade,
    SelfRAGGradingOutput,
    SelfRAGService,
)


class FakeRetriever:
    def __init__(self, responses=None, error=None):
        self.responses = list(responses or [])
        self.error = error
        self.calls = []

    def retrieve(self, query, *, top_k=5):
        self.calls.append((query, top_k))

        if self.error:
            raise self.error

        if not self.responses:
            return []

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response


class FakeStructuredLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.schemas = []
        self.messages = []

    def with_structured_output(self, schema, method=None):
        self.schemas.append((schema, method))
        return self

    def invoke(self, messages):
        self.messages.append(messages)

        if not self.responses:
            raise RuntimeError("No fake LLM response configured")

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response


def make_chunk(chunk_id, content="CPU troubleshooting information"):
    return {
        "chunk_id": chunk_id,
        "document_id": f"document-{chunk_id}",
        "chunk_index": 0,
        "content": content,
        "title": "Troubleshooting Guide",
        "source_name": "troubleshooting.txt",
        "source_type": "synthetic",
        "chunk_metadata": {"section": "diagnosis"},
        "document_metadata": {"category": "infrastructure"},
        "retrieval_rank": 1,
        "rrf_score": 0.03,
    }


def make_grading(chunk_ids, relevant_ids=None, refined_query=None):
    relevant_ids = set(relevant_ids or [])

    return SelfRAGGradingOutput(
        grades=[
            ChunkRelevanceGrade(
                chunk_id=chunk_id,
                relevant=chunk_id in relevant_ids,
                reason=(
                    "Contains relevant troubleshooting guidance."
                    if chunk_id in relevant_ids
                    else "Does not address the troubleshooting query."
                ),
            )
            for chunk_id in chunk_ids
        ],
        refined_query=refined_query,
    )


def patch_llm(monkeypatch, responses):
    fake_llm = FakeStructuredLLM(responses)

    monkeypatch.setattr(
        self_rag,
        "get_groq_llm",
        lambda: fake_llm,
    )

    return fake_llm


def test_service_rejects_invalid_top_k():
    with pytest.raises(ValueError, match="top_k"):
        SelfRAGService(top_k=0)

    with pytest.raises(ValueError, match="top_k"):
        SelfRAGService(top_k=True)


def test_service_rejects_empty_query():
    service = SelfRAGService(retriever=FakeRetriever())

    with pytest.raises(ValueError, match="Query"):
        service.retrieve("   ")


def test_retrieve_returns_relevant_initial_chunks(monkeypatch):
    chunks = [
        make_chunk("chunk-1"),
        make_chunk("chunk-2"),
    ]

    grading = make_grading(
        ["chunk-1", "chunk-2"],
        relevant_ids=["chunk-1"],
    )

    fake_llm = patch_llm(monkeypatch, [grading])
    retriever = FakeRetriever([chunks])

    result = SelfRAGService(retriever=retriever).retrieve(
        "CPU utilization problem"
    )

    assert len(result.relevant_chunks) == 1
    assert result.relevant_chunks[0]["chunk_id"] == "chunk-1"
    assert result.relevant_chunks[0]["relevance_reason"]
    assert result.relevant_chunks[0]["source_type"] == "synthetic"
    assert result.relevant_chunks[0]["chunk_metadata"] == {
        "section": "diagnosis"
    }

    assert result.original_query == "CPU utilization problem"
    assert result.final_query == "CPU utilization problem"
    assert result.refinement_attempted is False
    assert result.refinement_used is False
    assert result.limitations == []

    assert len(retriever.calls) == 1
    assert len(fake_llm.messages) == 1
    assert fake_llm.schemas == [
        (SelfRAGGradingOutput, "function_calling")
    ]


def test_retrieve_refines_query_once_and_returns_relevant_chunks(
    monkeypatch,
):
    initial_chunks = [
        make_chunk("chunk-1", "Unrelated database information"),
    ]

    refined_chunks = [
        make_chunk("chunk-2", "CPU saturation troubleshooting guidance"),
    ]

    initial_grading = make_grading(
        ["chunk-1"],
        refined_query="high CPU saturation troubleshooting",
    )

    refined_grading = make_grading(
        ["chunk-2"],
        relevant_ids=["chunk-2"],
    )

    fake_llm = patch_llm(
        monkeypatch,
        [initial_grading, refined_grading],
    )

    retriever = FakeRetriever([initial_chunks, refined_chunks])

    result = SelfRAGService(retriever=retriever).retrieve(
        "CPU issue"
    )

    assert result.original_query == "CPU issue"
    assert result.final_query == "high CPU saturation troubleshooting"
    assert result.refinement_attempted is True
    assert result.refinement_used is True
    assert [item["chunk_id"] for item in result.relevant_chunks] == [
        "chunk-2"
    ]

    assert retriever.calls == [
        ("CPU issue", 5),
        ("high CPU saturation troubleshooting", 5),
    ]

    assert len(fake_llm.messages) == 2


def test_retrieve_does_not_refine_when_initial_results_are_relevant(
    monkeypatch,
):
    chunks = [make_chunk("chunk-1")]

    grading = make_grading(
        ["chunk-1"],
        relevant_ids=["chunk-1"],
    )

    patch_llm(monkeypatch, [grading])
    retriever = FakeRetriever([chunks])

    result = SelfRAGService(retriever=retriever).retrieve("CPU issue")

    assert result.refinement_attempted is False
    assert len(retriever.calls) == 1


def test_retrieve_stops_when_grader_provides_no_refined_query(
    monkeypatch,
):
    chunks = [make_chunk("chunk-1")]
    grading = make_grading(["chunk-1"])

    patch_llm(monkeypatch, [grading])
    retriever = FakeRetriever([chunks])

    result = SelfRAGService(retriever=retriever).retrieve("CPU issue")

    assert result.relevant_chunks == []
    assert result.refinement_attempted is False
    assert result.refinement_used is False
    assert any("did not provide" in item for item in result.limitations)
    assert len(retriever.calls) == 1


def test_retrieve_rejects_identical_refined_query(monkeypatch):
    chunks = [make_chunk("chunk-1")]

    grading = make_grading(
        ["chunk-1"],
        refined_query="CPU issue",
    )

    patch_llm(monkeypatch, [grading])
    retriever = FakeRetriever([chunks])

    result = SelfRAGService(retriever=retriever).retrieve("CPU issue")

    assert result.refinement_attempted is False
    assert result.relevant_chunks == []
    assert len(retriever.calls) == 1


def test_retrieve_returns_empty_when_initial_search_has_no_results(
    monkeypatch,
):
    retriever = FakeRetriever([[]])

    result = SelfRAGService(retriever=retriever).retrieve("CPU issue")

    assert result.relevant_chunks == []
    assert result.refinement_attempted is False
    assert result.refinement_used is False
    assert len(retriever.calls) == 1


def test_retrieve_handles_initial_retrieval_failure():
    retriever = FakeRetriever(error=RuntimeError("Database unavailable"))

    result = SelfRAGService(retriever=retriever).retrieve("CPU issue")

    assert result.relevant_chunks == []
    assert any("retrieval failed" in item for item in result.limitations)


def test_retrieve_handles_initial_grading_failure(monkeypatch):
    chunks = [make_chunk("chunk-1")]

    patch_llm(
        monkeypatch,
        [RuntimeError("Groq unavailable")],
    )

    retriever = FakeRetriever([chunks])

    result = SelfRAGService(retriever=retriever).retrieve("CPU issue")

    assert result.relevant_chunks == []
    assert result.refinement_attempted is False
    assert any("grading failed" in item for item in result.limitations)


@pytest.mark.parametrize(
    "grading",
    [
        SelfRAGGradingOutput(
            grades=[],
            refined_query="better query",
        ),
        {
            "grades": [
                {
                    "chunk_id": "unknown-chunk",
                    "relevant": True,
                    "reason": "Relevant",
                }
            ],
            "refined_query": None,
        },
        {
            "grades": [
                {
                    "chunk_id": "chunk-1",
                    "relevant": True,
                    "reason": "Relevant",
                },
                {
                    "chunk_id": "chunk-1",
                    "relevant": True,
                    "reason": "Duplicate",
                },
            ],
            "refined_query": None,
        },
    ],
)
def test_retrieve_rejects_invalid_grader_chunk_ids(
    monkeypatch,
    grading,
):
    chunks = [make_chunk("chunk-1")]

    patch_llm(monkeypatch, [grading])
    retriever = FakeRetriever([chunks])

    result = SelfRAGService(retriever=retriever).retrieve("CPU issue")

    assert result.relevant_chunks == []
    assert any("grading failed" in item for item in result.limitations)


def test_retrieve_handles_refined_retrieval_failure(monkeypatch):
    initial_chunks = [make_chunk("chunk-1")]

    initial_grading = make_grading(
        ["chunk-1"],
        refined_query="CPU saturation troubleshooting",
    )

    patch_llm(monkeypatch, [initial_grading])

    retriever = FakeRetriever([
        initial_chunks,
        RuntimeError("Refined search failed"),
    ])

    result = SelfRAGService(retriever=retriever).retrieve("CPU issue")

    assert result.relevant_chunks == []
    assert result.refinement_attempted is True
    assert result.refinement_used is False
    assert any("Refined knowledge retrieval failed" in item for item in result.limitations)
    assert len(retriever.calls) == 2


def test_retrieve_handles_refined_grading_failure(monkeypatch):
    initial_chunks = [make_chunk("chunk-1")]
    refined_chunks = [make_chunk("chunk-2")]

    initial_grading = make_grading(
        ["chunk-1"],
        refined_query="CPU saturation troubleshooting",
    )

    patch_llm(
        monkeypatch,
        [
            initial_grading,
            RuntimeError("Refined grading failed"),
        ],
    )

    retriever = FakeRetriever([initial_chunks, refined_chunks])

    result = SelfRAGService(retriever=retriever).retrieve("CPU issue")

    assert result.relevant_chunks == []
    assert result.refinement_attempted is True
    assert result.refinement_used is False
    assert any("Refined knowledge relevance grading failed" in item for item in result.limitations)


def test_retrieve_stops_after_one_refinement_when_no_results_remain(
    monkeypatch,
):
    initial_chunks = [make_chunk("chunk-1")]
    refined_chunks = [make_chunk("chunk-2")]

    initial_grading = make_grading(
        ["chunk-1"],
        refined_query="CPU saturation troubleshooting",
    )

    refined_grading = make_grading(
        ["chunk-2"],
        refined_query="another query",
    )

    patch_llm(
        monkeypatch,
        [initial_grading, refined_grading],
    )

    retriever = FakeRetriever([initial_chunks, refined_chunks])

    result = SelfRAGService(retriever=retriever).retrieve("CPU issue")

    assert result.relevant_chunks == []
    assert result.refinement_attempted is True
    assert result.refinement_used is False
    assert len(retriever.calls) == 2


def test_retrieve_uses_custom_top_k(monkeypatch):
    chunks = [make_chunk("chunk-1")]

    grading = make_grading(
        ["chunk-1"],
        relevant_ids=["chunk-1"],
    )

    patch_llm(monkeypatch, [grading])

    retriever = FakeRetriever([chunks])

    result = SelfRAGService(
        retriever=retriever,
        top_k=3,
    ).retrieve("CPU issue", top_k=2)

    assert len(result.relevant_chunks) == 1
    assert retriever.calls == [("CPU issue", 2)]
