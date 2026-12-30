
from collections.abc import Iterable
from math import log2


def _validate_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")


def _validate_ranked_ids(ranked_ids: Iterable[str]) -> list[str]:
    if isinstance(ranked_ids, (str, bytes)):
        raise TypeError("ranked_ids must be an iterable of chunk IDs")

    ids = list(ranked_ids)

    if any(not isinstance(item, str) or not item.strip() for item in ids):
        raise ValueError("Every ranked chunk ID must be a non-empty string")

    if len(ids) != len(set(ids)):
        raise ValueError("ranked_ids cannot contain duplicate chunk IDs")

    return ids


def _validate_relevant_ids(relevant_ids: Iterable[str]) -> set[str]:
    if isinstance(relevant_ids, (str, bytes)):
        raise TypeError("relevant_ids must be an iterable of chunk IDs")

    ids = list(relevant_ids)

    if any(not isinstance(item, str) or not item.strip() for item in ids):
        raise ValueError("Every relevant chunk ID must be a non-empty string")

    return set(ids)


def precision_at_k(
    ranked_ids: Iterable[str],
    relevant_ids: Iterable[str],
    k: int = 5,
) -> float:
    """Calculate Precision@K for ranked retrieval results."""

    _validate_k(k)
    ranked = _validate_ranked_ids(ranked_ids)
    relevant = _validate_relevant_ids(relevant_ids)

    if not ranked:
        return 0.0

    selected = ranked[:k]
    relevant_count = sum(item in relevant for item in selected)

    return relevant_count / k


def recall_at_k(
    ranked_ids: Iterable[str],
    relevant_ids: Iterable[str],
    k: int = 5,
) -> float:
    """Calculate Recall@K for ranked retrieval results."""

    _validate_k(k)
    ranked = _validate_ranked_ids(ranked_ids)
    relevant = _validate_relevant_ids(relevant_ids)

    if not relevant:
        return 0.0

    selected = ranked[:k]
    relevant_count = sum(item in relevant for item in selected)

    return relevant_count / len(relevant)


def reciprocal_rank(
    ranked_ids: Iterable[str],
    relevant_ids: Iterable[str],
) -> float:
    """Calculate reciprocal rank of the first relevant result."""

    ranked = _validate_ranked_ids(ranked_ids)
    relevant = _validate_relevant_ids(relevant_ids)

    for rank, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    ranked_ids: Iterable[str],
    relevant_ids: Iterable[str],
    k: int = 5,
) -> float:
    """Calculate binary-relevance Normalized Discounted Cumulative Gain."""

    _validate_k(k)
    ranked = _validate_ranked_ids(ranked_ids)
    relevant = _validate_relevant_ids(relevant_ids)

    selected = ranked[:k]

    dcg = sum(
        1.0 / log2(rank + 1)
        for rank, chunk_id in enumerate(selected, start=1)
        if chunk_id in relevant
    )

    ideal_relevant_count = min(len(relevant), k)

    if ideal_relevant_count == 0:
        return 0.0

    ideal_dcg = sum(
        1.0 / log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / ideal_dcg


def evaluate_retrieval(
    ranked_ids: Iterable[str],
    relevant_ids: Iterable[str],
    k: int = 5,
) -> dict[str, float]:
    """Calculate all retrieval metrics for a single query."""

    _validate_k(k)
    ranked = _validate_ranked_ids(ranked_ids)
    relevant = _validate_relevant_ids(relevant_ids)

    return {
        f"precision@{k}": precision_at_k(ranked, relevant, k),
        f"recall@{k}": recall_at_k(ranked, relevant, k),
        "mrr": reciprocal_rank(ranked, relevant),
        f"ndcg@{k}": ndcg_at_k(ranked, relevant, k),
    }
