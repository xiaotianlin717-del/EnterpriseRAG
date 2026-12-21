"""Tests for the EnterpriseRAG performance benchmark helpers."""

import csv
import json

import pytest

from backend.evaluation.performance import (
    percentile,
    render_markdown_report,
    save_reports,
    summarize_latency,
)


def test_percentile_uses_nearest_rank():
    values = [10, 20, 30, 40]
    assert percentile(values, 0.50) == 20
    assert percentile(values, 0.95) == 40
    assert percentile(values, 0.99) == 40


def test_percentile_handles_empty_and_invalid_quantile():
    assert percentile([], 0.95) == 0.0
    with pytest.raises(ValueError):
        percentile([1, 2], 1.1)


def test_summarize_latency_calculates_tail_latency():
    result = summarize_latency([10, 20, 30, 40])
    assert result["count"] == 4
    assert result["mean_ms"] == 25.0
    assert result["p50_ms"] == 20.0
    assert result["p95_ms"] == 40.0
    assert result["p99_ms"] == 40.0


def test_summarize_latency_empty():
    result = summarize_latency([])
    assert result["count"] == 0
    assert result["p95_ms"] == 0.0


def sample_results():
    return {
        "schema_version": "1.0",
        "generated_at": "2026-12-16T00:00:00+00:00",
        "target": "backend.app.services.retrieval.retrieve_chunks",
        "scope": "service-level test",
        "user_id": 1,
        "config": {
            "query_count": 2,
            "warmup_requests": 1,
            "requests_per_concurrency": 4,
            "concurrency_levels": [1, 5],
            "top_k": 5,
            "min_similarity": 0.0,
            "bm25_hot_repeats": 2,
            "concurrency_cache_state": "BM25 warm cache",
        },
        "warmup": summarize_latency([12.0]),
        "bm25_cache": {
            "cold": {"latency_ms": 100.0, "result_count": 5},
            "hot": {
                "latency": summarize_latency([5.0, 6.0]),
                "mean_results": 5.0,
            },
            "cache_stats_after_hot": {"cached_users": 1},
        },
        "load_tests": [
            {
                "concurrency": 1,
                "requested": 4,
                "completed": 4,
                "succeeded": 4,
                "failed": 0,
                "error_rate": 0.0,
                "error_types": {},
                "wall_time_ms": 100.0,
                "qps": 40.0,
                "successful_qps": 40.0,
                "latency": summarize_latency([20.0, 21.0, 22.0, 23.0]),
                "mean_results_per_success": 5.0,
                "resources": {
                    "cpu_avg_percent": 20.0,
                    "cpu_peak_percent": 30.0,
                    "memory_start_mb": 100.0,
                    "memory_peak_mb": 120.0,
                    "memory_end_mb": 110.0,
                },
            }
        ],
    }


def test_markdown_report_contains_key_metrics():
    report = render_markdown_report(sample_results())
    assert "P95" in report
    assert "BM25 缓存" in report
    assert "40.000" in report


def test_save_reports_creates_json_csv_and_markdown(tmp_path):
    results = sample_results()
    json_path, csv_path, markdown_path = save_reports(results, tmp_path)

    assert json_path.exists()
    assert csv_path.exists()
    assert markdown_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["load_tests"][0]["concurrency"] == 1

    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert {row["row_type"] for row in rows} == {"bm25_cache", "load_test"}
    assert "P95" in markdown_path.read_text(encoding="utf-8")
