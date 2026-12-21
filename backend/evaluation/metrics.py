"""Retrieval metrics and dataset-level aggregation for EnterpriseRAG.

Relevant chunks are those with a relevance grade greater than zero.
NDCG uses graded gain: gain(rel) = 2**rel - 1.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from backend.evaluation.schemas import GoldenQuery


DEFAULT_RECALL_KS: tuple[int, ...] = (1, 3, 5, 10)
DEFAULT_MRR_KS: tuple[int, ...] = (1, 3, 5, 10)
DEFAULT_NDCG_KS: tuple[int, ...] = (3, 5, 10)


def _validate_k(k: int) -> None:
    """Validate a positive cutoff."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k 必须是正整数")


def _validated_ranked_ids(chunk_ids: Sequence[str]) -> list[str]:
    """Validate IDs while preserving their original rank positions."""
    ranked: list[str] = []
    for chunk_id in chunk_ids:
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("检索结果中的 chunk_id 必须是非空字符串")
        ranked.append(chunk_id.strip())
    return ranked


def _unique_ranked_ids(chunk_ids: Sequence[str]) -> list[str]:
    """Return unique IDs in first-occurrence order for result serialization."""
    unique: list[str] = []
    seen: set[str] = set()
    for chunk_id in _validated_ranked_ids(chunk_ids):
        if chunk_id not in seen:
            seen.add(chunk_id)
            unique.append(chunk_id)
    return unique


def _positive_relevance(relevant_chunks: Mapping[str, int]) -> dict[str, int]:
    """Validate labels and retain only positively relevant chunks."""
    positive: dict[str, int] = {}
    for chunk_id, grade in relevant_chunks.items():
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("标注中的 chunk_id 必须是非空字符串")
        if isinstance(grade, bool) or not isinstance(grade, int) or not 0 <= grade <= 3:
            raise ValueError(f"相关性等级必须是 0-3 的整数: {chunk_id}={grade}")
        if grade > 0:
            positive[chunk_id.strip()] = grade
    return positive


def recall_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunks: Mapping[str, int],
    k: int,
) -> float:
    """Calculate Recall@K.

    Recall@K = relevant unique chunks in the first K results /
               all positively relevant chunks in the ground-truth labels.

    A query with no positive relevant labels returns 0.0. Duplicate retrieved
    IDs count once, at their first rank.
    """
    _validate_k(k)
    relevant = _positive_relevance(relevant_chunks)
    if not relevant:
        return 0.0
    ranked = _validated_ranked_ids(retrieved_chunk_ids)[:k]
    hits = len(set(ranked) & set(relevant))
    return hits / len(relevant)


def mrr_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunks: Mapping[str, int],
    k: int,
) -> float:
    """Calculate MRR@K as the reciprocal rank of the first relevant result.

    MRR@K = 1 / rank(first relevant result), or 0 when no relevant result
    appears in the first K unique results.
    """
    _validate_k(k)
    relevant = _positive_relevance(relevant_chunks)
    if not relevant:
        return 0.0
    for rank, chunk_id in enumerate(_validated_ranked_ids(retrieved_chunk_ids)[:k], 1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunks: Mapping[str, int],
    k: int,
) -> float:
    """Calculate graded NDCG@K using gain(rel) = 2**rel - 1.

    DCG@K = sum((2**rel_i - 1) / log2(i + 1)), for ranks i starting at 1.
    IDCG@K is the DCG of the ideal ordering of all known relevance labels.
    NDCG@K = DCG@K / IDCG@K.

    A query with no positive relevance labels returns 0.0.
    """
    import math

    _validate_k(k)
    relevance = _positive_relevance(relevant_chunks)
    if not relevance:
        return 0.0

    ranked = _validated_ranked_ids(retrieved_chunk_ids)[:k]
    seen_relevant: set[str] = set()
    dcg = 0.0
    for rank, chunk_id in enumerate(ranked, 1):
        grade = relevance.get(chunk_id, 0)
        if grade > 0 and chunk_id not in seen_relevant:
            dcg += (2**grade - 1) / math.log2(rank + 1)
            seen_relevant.add(chunk_id)

    ideal_grades = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, 1)
    )
    return dcg / idcg if idcg else 0.0


def evaluate_query(
    query: GoldenQuery,
    retrieved_chunk_ids: Sequence[str],
    *,
    recall_ks: Sequence[int] = DEFAULT_RECALL_KS,
    mrr_ks: Sequence[int] = DEFAULT_MRR_KS,
    ndcg_ks: Sequence[int] = DEFAULT_NDCG_KS,
) -> dict[str, Any]:
    """Evaluate one GoldenQuery and return a JSON-serializable result."""
    metrics: dict[str, float] = {}
    for k in recall_ks:
        metrics[f"recall@{k}"] = recall_at_k(
            retrieved_chunk_ids, query.relevant_chunks, k
        )
    for k in mrr_ks:
        metrics[f"mrr@{k}"] = mrr_at_k(
            retrieved_chunk_ids, query.relevant_chunks, k
        )
    for k in ndcg_ks:
        metrics[f"ndcg@{k}"] = ndcg_at_k(
            retrieved_chunk_ids, query.relevant_chunks, k
        )

    has_relevant = any(grade > 0 for grade in query.relevant_chunks.values())
    return {
        "query_id": query.query_id,
        "query_type": query.query_type,
        "answerable": query.answerable,
        "has_relevant_labels": has_relevant,
        "retrieved_chunk_ids": _unique_ranked_ids(retrieved_chunk_ids),
        "metrics": metrics,
    }


def _mean_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, float | None]:
    """Macro-average metric values over rows with positive relevance labels."""
    eligible = [row for row in rows if row["has_relevant_labels"]]
    if not eligible:
        return {}
    metric_names = eligible[0]["metrics"].keys()
    return {
        name: sum(row["metrics"][name] for row in eligible) / len(eligible)
        for name in metric_names
    }


def evaluate_dataset(
    queries: Sequence[GoldenQuery],
    rankings: Mapping[str, Sequence[str]],
    *,
    recall_ks: Sequence[int] = DEFAULT_RECALL_KS,
    mrr_ks: Sequence[int] = DEFAULT_MRR_KS,
    ndcg_ks: Sequence[int] = DEFAULT_NDCG_KS,
) -> dict[str, Any]:
    """Evaluate a dataset, including per-query and per-query-type summaries.

    `rankings` maps query_id to the ordered list of retrieved Chunk IDs.
    Queries with no positive relevance labels (typically no-answer queries)
    are included in per-query output and counted separately, then excluded
    from retrieval-quality macro averages. This keeps no-answer cases from
    artificially lowering ranking metrics; answer abstention should be
    evaluated with a separate answerability metric.
    """
    per_query = [
        evaluate_query(
            query,
            rankings.get(query.query_id, ()),
            recall_ks=recall_ks,
            mrr_ks=mrr_ks,
            ndcg_ks=ndcg_ks,
        )
        for query in queries
    ]

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_query:
        grouped[row["query_type"]].append(row)

    scored_count = sum(row["has_relevant_labels"] for row in per_query)
    skipped_count = len(per_query) - scored_count

    return {
        "total_queries": len(per_query),
        "scored_queries": scored_count,
        "queries_without_positive_relevance": skipped_count,
        "metrics": _mean_metrics(per_query),
        "by_query_type": {
            query_type: {
                "total_queries": len(rows),
                "scored_queries": sum(row["has_relevant_labels"] for row in rows),
                "queries_without_positive_relevance": sum(
                    not row["has_relevant_labels"] for row in rows
                ),
                "metrics": _mean_metrics(rows),
            }
            for query_type, rows in sorted(grouped.items())
        },
        "per_query": per_query,
    }
