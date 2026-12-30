
import math

import pytest

from incident_copilot.knowledge.evaluation import (
    evaluate_retrieval,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


@pytest.fixture
def ranked_ids():
    return ["chunk-1", "chunk-2", "chunk-3", "chunk-4", "chunk-5"]


@pytest.fixture
def relevant_ids():
    return {"chunk-2", "chunk-4", "chunk-6"}


# -------------------------------------------------------------------
# Precision@K
# -------------------------------------------------------------------


def test_precision_at_k(ranked_ids, relevant_ids):
    assert precision_at_k(ranked_ids, relevant_ids, k=5) == 2 / 5


def test_precision_at_k_with_perfect_results():
    assert precision_at_k(
        ["a", "b", "c"],
        {"a", "b", "c"},
        k=3,
    ) == 1.0


def test_precision_at_k_with_no_relevant_results():
    assert precision_at_k(
        ["a", "b", "c"],
        {"x", "y"},
        k=3,
    ) == 0.0


def test_precision_at_k_with_fewer_results_than_k():
    assert precision_at_k(
        ["a"],
        {"a"},
        k=5,
    ) == 0.2


def test_precision_at_k_with_empty_results():
    assert precision_at_k([], {"a"}, k=5) == 0.0


# -------------------------------------------------------------------
# Recall@K
# -------------------------------------------------------------------


def test_recall_at_k(ranked_ids, relevant_ids):
    assert recall_at_k(ranked_ids, relevant_ids, k=5) == 2 / 3


def test_recall_at_k_with_all_relevant_results():
    assert recall_at_k(
        ["a", "b"],
        {"a", "b"},
        k=2,
    ) == 1.0


def test_recall_at_k_with_no_relevant_results():
    assert recall_at_k(
        ["a", "b"],
        {"x", "y"},
        k=2,
    ) == 0.0


def test_recall_at_k_with_empty_relevant_set():
    assert recall_at_k(
        ["a", "b"],
        set(),
        k=2,
    ) == 0.0


# -------------------------------------------------------------------
# Mean Reciprocal Rank
# -------------------------------------------------------------------


def test_reciprocal_rank_first_result_relevant():
    assert reciprocal_rank(
        ["a", "b", "c"],
        {"a"},
    ) == 1.0


def test_reciprocal_rank_second_result_relevant():
    assert reciprocal_rank(
        ["a", "b", "c"],
        {"b"},
    ) == 0.5


def test_reciprocal_rank_third_result_relevant():
    assert reciprocal_rank(
        ["a", "b", "c"],
        {"c"},
    ) == pytest.approx(1 / 3)


def test_reciprocal_rank_uses_first_relevant_result():
    assert reciprocal_rank(
        ["a", "b", "c"],
        {"b", "c"},
    ) == 0.5


def test_reciprocal_rank_with_no_relevant_result():
    assert reciprocal_rank(
        ["a", "b"],
        {"x"},
    ) == 0.0


# -------------------------------------------------------------------
# NDCG@K
# -------------------------------------------------------------------


def test_ndcg_at_k_with_perfect_ranking():
    assert ndcg_at_k(
        ["a", "b", "c"],
        {"a", "b", "c"},
        k=3,
    ) == pytest.approx(1.0)


def test_ndcg_at_k_with_imperfect_ranking():
    actual = ndcg_at_k(
        ["c", "x", "b"],
        {"a", "b", "c"},
        k=3,
    )

    assert actual < 1.0
    assert actual > 0.0


def test_ndcg_at_k_with_no_relevant_results():
    assert ndcg_at_k(
        ["a", "b"],
        {"x", "y"},
        k=2,
    ) == 0.0


def test_ndcg_at_k_with_empty_results():
    assert ndcg_at_k([], {"a", "b"}, k=5) == 0.0


def test_ndcg_at_k_ignores_results_after_k():
    assert ndcg_at_k(
        ["x", "y", "a"],
        {"a", "b"},
        k=2,
    ) == 0.0


def test_ndcg_at_k_with_one_relevant_result():
    assert ndcg_at_k(
        ["x", "a", "b"],
        {"a"},
        k=2,
    ) == pytest.approx(1 / math.log2(3))


# -------------------------------------------------------------------
# Combined evaluation
# -------------------------------------------------------------------


def test_evaluate_retrieval_returns_all_metrics():
    result = evaluate_retrieval(
        ["a", "b", "c"],
        {"b", "c"},
        k=3,
    )

    assert result == {
        "precision@3": pytest.approx(2 / 3),
        "recall@3": 1.0,
        "mrr": 0.5,
        "ndcg@3": pytest.approx(
            (1 / math.log2(3) + 1 / math.log2(4))
            / (1 + 1 / math.log2(3))
        ),
    }


def test_evaluate_retrieval_with_empty_results():
    result = evaluate_retrieval(
        [],
        {"a", "b"},
        k=5,
    )

    assert result == {
        "precision@5": 0.0,
        "recall@5": 0.0,
        "mrr": 0.0,
        "ndcg@5": 0.0,
    }


# -------------------------------------------------------------------
# Input validation
# -------------------------------------------------------------------


@pytest.mark.parametrize("k", [0, -1, True, False, 1.5, "5"])
def test_metrics_reject_invalid_k(k):
    with pytest.raises(ValueError, match="k must be a positive integer"):
        precision_at_k(["a"], {"a"}, k=k)


@pytest.mark.parametrize(
    "metric",
    [
        precision_at_k,
        recall_at_k,
        ndcg_at_k,
    ],
)
def test_k_based_metrics_handle_empty_ranked_results(metric):
    assert metric([], {"a"}, k=5) == 0.0


def test_reciprocal_rank_rejects_duplicate_ranked_ids():
    with pytest.raises(ValueError, match="duplicate"):
        reciprocal_rank(["a", "a"], {"a"})


def test_precision_rejects_duplicate_ranked_ids():
    with pytest.raises(ValueError, match="duplicate"):
        precision_at_k(["a", "a"], {"a"}, k=2)


def test_metrics_reject_string_instead_of_id_iterable():
    with pytest.raises(TypeError, match="iterable of chunk IDs"):
        precision_at_k("chunk-1", {"chunk-1"}, k=1)


def test_metrics_reject_empty_chunk_ids():
    with pytest.raises(ValueError, match="non-empty string"):
        recall_at_k(["a", ""], {"a"}, k=2)


def test_metrics_reject_non_string_chunk_ids():
    with pytest.raises(ValueError, match="non-empty string"):
        reciprocal_rank(["a", 123], {"a"})


def test_metrics_reject_duplicate_ranked_ids_even_outside_k():
    with pytest.raises(ValueError, match="duplicate"):
        precision_at_k(
            ["a", "b", "c", "a"],
            {"a"},
            k=2,
        )
