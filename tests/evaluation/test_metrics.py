"""Unit tests for Recall@K, MRR@K, NDCG@K, and dataset aggregation."""

import math

import pytest

from backend.evaluation.metrics import (
    evaluate_dataset,
    evaluate_query,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from backend.evaluation.schemas import GoldenQuery


def make_query(
    query_id="q001",
    query_type="technical",
    relevant_chunks=None,
    answerable=True,
):
    return GoldenQuery.model_validate(
        {
            "query_id": query_id,
            "query": "测试检索指标",
            "query_type": query_type,
            "relevant_chunks": (
                {"A": 3, "B": 2} if relevant_chunks is None else relevant_chunks
            ),
            "answerable": answerable,
        }
    )


def test_recall_at_k_basic():
    assert recall_at_k(["X", "A", "B"], {"A": 3, "B": 2}, 2) == 0.5


def test_recall_at_k_all_relevant_retrieved():
    assert recall_at_k(["B", "A"], {"A": 3, "B": 2}, 10) == 1.0


def test_recall_at_k_no_relevant_labels_returns_zero():
    assert recall_at_k(["A", "B"], {}, 5) == 0.0


def test_recall_at_k_grade_zero_is_irrelevant():
    assert recall_at_k(["A"], {"A": 0, "B": 2}, 1) == 0.0


def test_mrr_at_k_first_relevant_rank():
    assert mrr_at_k(["X", "Y", "B", "A"], {"A": 3, "B": 2}, 3) == pytest.approx(1 / 3)


def test_mrr_at_k_no_hit_returns_zero():
    assert mrr_at_k(["X", "Y"], {"A": 3}, 2) == 0.0


def test_mrr_at_k_hit_outside_cutoff_returns_zero():
    assert mrr_at_k(["X", "A"], {"A": 3}, 1) == 0.0


def test_ndcg_at_k_ideal_order_is_one():
    assert ndcg_at_k(["A", "B"], {"A": 3, "B": 2}, 2) == pytest.approx(1.0)


def test_ndcg_at_k_reversed_order_is_discounted():
    expected = (3 / math.log2(2) + 7 / math.log2(3)) / (
        7 / math.log2(2) + 3 / math.log2(3)
    )
    assert ndcg_at_k(["B", "A"], {"A": 3, "B": 2}, 2) == pytest.approx(expected)


def test_ndcg_at_k_no_relevant_returns_zero():
    assert ndcg_at_k(["X"], {}, 3) == 0.0


def test_duplicate_retrieved_ids_count_once():
    assert recall_at_k(["A", "A", "B"], {"A": 3, "B": 2}, 2) == 0.5
    assert mrr_at_k(["X", "A", "A"], {"A": 3}, 3) == 0.5


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k_raises(k):
    with pytest.raises(ValueError):
        recall_at_k(["A"], {"A": 3}, k)


def test_invalid_chunk_id_raises():
    with pytest.raises(ValueError):
        recall_at_k([""], {"A": 3}, 1)


def test_invalid_relevance_grade_raises():
    with pytest.raises(ValueError):
        recall_at_k(["A"], {"A": 4}, 1)


def test_evaluate_query_returns_each_metric_family():
    result = evaluate_query(
        make_query(),
        ["A", "X", "B"],
        recall_ks=(1, 3),
        mrr_ks=(1, 3),
        ndcg_ks=(3,),
    )
    assert result["query_id"] == "q001"
    assert result["metrics"]["recall@1"] == 0.5
    assert result["metrics"]["mrr@3"] == 1.0
    assert "ndcg@3" in result["metrics"]


def test_dataset_macro_average_and_query_type_breakdown():
    queries = [
        make_query("q001", "technical", {"A": 3}),
        make_query("q002", "keyword", {"B": 2}),
        make_query("q003", "no_answer", {}, answerable=False),
    ]
    rankings = {
        "q001": ["A"],
        "q002": ["X", "B"],
        "q003": ["noise"],
    }

    result = evaluate_dataset(
        queries,
        rankings,
        recall_ks=(1,),
        mrr_ks=(1,),
        ndcg_ks=(1,),
    )

    assert result["total_queries"] == 3
    assert result["scored_queries"] == 2
    assert result["queries_without_positive_relevance"] == 1
    assert result["metrics"]["recall@1"] == pytest.approx(0.5)
    assert result["by_query_type"]["technical"]["metrics"]["recall@1"] == 1.0
    assert result["by_query_type"]["keyword"]["metrics"]["mrr@1"] == 0.0
    assert result["by_query_type"]["no_answer"]["metrics"] == {}


def test_missing_ranking_is_evaluated_as_empty_results():
    query = make_query("q001", "technical", {"A": 3})
    result = evaluate_dataset([query], {}, recall_ks=(5,))
    assert result["metrics"]["recall@5"] == 0.0
    assert result["per_query"][0]["retrieved_chunk_ids"] == []
