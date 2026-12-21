"""Tests for A-E orchestration, metric aggregation, and export."""

import csv
import json

from backend.evaluation.experiments import (
    run_experiments,
    save_experiment_results,
    summarize_timings,
)
from backend.evaluation.retrieval_adapters import (
    EXPERIMENT_METHODS,
    RetrievalOutcome,
)
from backend.evaluation.schemas import GoldenQuery


def query(query_id, query_type, relevant, rewritten_query=None):
    history = (
        [{"role": "user", "content": "介绍混合检索"}]
        if query_type == "multi_turn"
        else []
    )
    return GoldenQuery.model_validate(
        {
            "query_id": query_id,
            "query": "它的检索效果如何？" if history else "检索问题",
            "query_type": query_type,
            "relevant_chunks": relevant,
            "history": history,
            "rewritten_query": rewritten_query,
            "answerable": bool(any(v > 0 for v in relevant.values())),
        }
    )


def fake_adapter(**kwargs):
    method = kwargs["method"]
    query_text = kwargs["query"]
    if method == "dense":
        ids = ["A", "X"]
    elif method == "bm25":
        ids = ["X", "A"]
    elif method == "hybrid":
        ids = ["A", "B"]
    elif method == "hybrid_reranker":
        ids = ["B", "A"]
    else:
        ids = ["A", "B"] if kwargs["rewritten_query"] else ["X"]

    return RetrievalOutcome(
        results=[{"chunk_id": item} for item in ids],
        query_used=kwargs["rewritten_query"] or query_text
        if method == "hybrid_reranker_rewrite"
        else query_text,
        rewrite_applied=(
            method == "hybrid_reranker_rewrite"
            and bool(kwargs["rewritten_query"])
        ),
        timings_ms={
            "embedding_ms": 1.0,
            "dense_ms": 2.0,
            "document_mapping_ms": 0.5,
            "bm25_ms": 3.0,
            "rrf_ms": 0.2,
            "reranker_ms": 4.0,
            "total_ms": 10.0,
        },
    )


def test_run_experiments_executes_all_five_methods():
    queries = [
        query("q1", "technical", {"A": 3, "B": 2}),
        query(
            "q2",
            "multi_turn",
            {"A": 2},
            rewritten_query="混合检索的性能表现",
        ),
        query("q3", "no_answer", {}, None),
    ]
    result = run_experiments(
        queries,
        db=object(),
        user_id=12,
        top_k=2,
        adapter=fake_adapter,
    )

    assert list(result["experiments"]) == list(EXPERIMENT_METHODS)
    assert result["dataset"]["total_queries"] == 3
    assert result["experiment_config"]["candidate_k"] == 10
    assert result["experiments"]["dense"]["metrics"]["recall@5"] >= 0
    assert result["experiments"]["hybrid_reranker_rewrite"]["rewrite_applied_count"] == 1
    assert result["experiments"]["hybrid_reranker_rewrite"]["per_query"][1]["query_used"] == "混合检索的性能表现"


def test_no_answer_query_is_counted_and_excluded_from_macro_average():
    queries = [
        query("q1", "technical", {"A": 3}),
        query("q2", "no_answer", {}),
    ]
    result = run_experiments(
        queries,
        db=object(),
        user_id=12,
        top_k=2,
        adapter=fake_adapter,
    )
    assert result["experiments"]["dense"]["per_query"][1]["has_relevant_labels"] is False
    assert result["experiments"]["dense"]["metrics"]


def test_save_results_creates_json_and_csv(tmp_path):
    queries = [query("q1", "technical", {"A": 3})]
    result = run_experiments(
        queries,
        db=object(),
        user_id=12,
        top_k=2,
        adapter=fake_adapter,
    )
    json_path, csv_path = save_experiment_results(result, tmp_path)

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded["experiments"]) == 5
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5
    assert {"experiment", "query_id", "recall@5", "total_ms"} <= set(rows[0])


def test_timing_summary_calculates_mean_and_percentiles():
    rows = [
        {"timings_ms": {"total_ms": 10.0}},
        {"timings_ms": {"total_ms": 20.0}},
        {"timings_ms": {"total_ms": 30.0}},
    ]
    summary = summarize_timings(rows)
    assert summary["total_ms"]["mean"] == 20.0
    assert summary["total_ms"]["p50"] == 20.0
    assert summary["total_ms"]["p95"] == 30.0
    assert summary["total_ms"]["max"] == 30.0
