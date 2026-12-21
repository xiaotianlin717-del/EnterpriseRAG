"""Pure unit tests for the EnterpriseRAG scale benchmark helpers."""

import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "backend"
    / "evaluation"
    / "scale_benchmark.py"
)
SPEC = importlib.util.spec_from_file_location("scale_benchmark_under_test", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_candidate_k_uses_production_policy():
    assert MODULE.candidate_k_for(1) == 10
    assert MODULE.candidate_k_for(5) == 15
    assert MODULE.candidate_k_for(10) == 30


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_candidate_k_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        MODULE.candidate_k_for(value)


def test_percentile_nearest_rank():
    assert MODULE.percentile([10, 20, 30, 40], 0.50) == 20
    assert MODULE.percentile([10, 20, 30, 40], 0.95) == 40
    assert MODULE.percentile([10, 20, 30, 40], 0.99) == 40
    assert MODULE.percentile([], 0.95) == 0.0


def test_percentile_rejects_invalid_input():
    with pytest.raises(ValueError):
        MODULE.percentile([1, 2], 1.2)
    with pytest.raises(ValueError):
        MODULE.percentile([1, float("nan")], 0.5)


def test_summarize_latency():
    result = MODULE.summarize_latency([10, 20, 30, 40])
    assert result["count"] == 4
    assert result["mean_ms"] == 25
    assert result["p50_ms"] == 20
    assert result["p95_ms"] == 40


def test_build_synthetic_texts_exact_size_and_deterministic():
    first = MODULE.build_synthetic_texts(128, seed=42)
    second = MODULE.build_synthetic_texts(128, seed=42)
    assert len(first) == 128
    assert first == second


def test_build_synthetic_texts_changes_with_seed():
    assert MODULE.build_synthetic_texts(20, 1) != MODULE.build_synthetic_texts(20, 2)


@pytest.mark.parametrize("value", ["", "0,100", "100,-1", "1,x", "1,1"])
def test_parse_int_list_rejects_invalid(value):
    with pytest.raises(Exception):
        MODULE.parse_int_list(value)


def test_parse_int_list_accepts_values():
    assert MODULE.parse_int_list("100, 500,1000") == (100, 500, 1000)


def test_parse_strategy_list_accepts_valid_values():
    assert MODULE.parse_strategy_list("dense,bm25") == ("dense", "bm25")


@pytest.mark.parametrize("value", ["", "unknown", "dense,dense", "dense,hybrid,unknown"])
def test_parse_strategy_list_rejects_invalid(value):
    with pytest.raises(Exception):
        MODULE.parse_strategy_list(value)


def test_markdown_report_has_expected_sections():
    report = {
        "generated_at": "2026-12-17T00:00:00+00:00",
        "scope": "unit test",
        "config": {"strategies": ["dense", "bm25"]},
        "scale_results": [{
            "chunk_count": 100,
            "status": "success",
            "candidate_k": 15,
            "bm25_cache": {
                "cold": {"latency_ms": 10, "result_count": 5},
                "hot": {"p95_ms": 2},
            },
            "reranker": {"initialization_ms": 100},
            "experiments": {
                "dense": {"metrics": {"latency": {"p95_ms": 3}}},
                "bm25": {"metrics": {"latency": {"p95_ms": 2}}},
                "hybrid": {"metrics": {"latency": {"p95_ms": 4}}},
                "hybrid_reranker": {"metrics": {
                    "latency": {"p95_ms": 5},
                    "mean_reranker_input_count": 15,
                }},
            },
        }],
    }
    output = MODULE.render_markdown_report(report)
    assert "规模化检索性能报告" in output
    assert "Dense P95" in output
    assert "BM25 冷热缓存" in output
    assert "Candidate-K" in output
