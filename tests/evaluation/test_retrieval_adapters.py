"""Unit tests for the production-backed A-E retrieval adapters."""

from types import SimpleNamespace

import pytest

from backend.evaluation import retrieval_adapters as adapters


def chunk(chunk_id):
    return {
        "chunk_id": chunk_id,
        "document_id": 1,
        "filename": "doc.pdf",
        "chunk_index": 0,
        "content": f"content-{chunk_id}",
        "distance": 0.1,
        "similarity": 0.9,
    }


@pytest.fixture
def patched_retrieval(monkeypatch):
    calls = {"dense": [], "bm25": [], "rrf": [], "rerank": []}

    def dense(db, user_id, query, candidate_k, min_similarity):
        calls["dense"].append((query, candidate_k))
        return [chunk("D1"), chunk("D2")], {
            "embedding_ms": 1.0,
            "dense_ms": 2.0,
            "document_mapping_ms": 0.5,
        }

    def bm25(**kwargs):
        calls["bm25"].append((kwargs["query"], kwargs["top_k"]))
        return [chunk("B1"), chunk("D1")]

    def rrf(**kwargs):
        calls["rrf"].append((kwargs["top_k"], len(kwargs["dense_results"]), len(kwargs["bm25_results"])))
        return [chunk("R1"), chunk("R2"), chunk("R3")]

    def rerank(query, chunks, top_k):
        calls["rerank"].append((query, top_k))
        return chunks[:top_k]

    monkeypatch.setattr(adapters, "_retrieve_dense", dense)
    monkeypatch.setattr(adapters, "retrieve_bm25_chunks", bm25)
    monkeypatch.setattr(adapters, "_rrf_fusion", rrf)
    monkeypatch.setattr(adapters, "rerank_chunks", rerank)
    return calls


def test_dense_experiment_uses_dense_only(patched_retrieval):
    result = adapters.run_retrieval_experiment(
        None, 7, "query", "dense", top_k=1
    )
    assert [item["chunk_id"] for item in result.results] == ["D1"]
    assert len(patched_retrieval["dense"]) == 1
    assert patched_retrieval["bm25"] == []
    assert patched_retrieval["rrf"] == []
    assert patched_retrieval["rerank"] == []


def test_bm25_experiment_uses_bm25_only(patched_retrieval):
    result = adapters.run_retrieval_experiment(
        None, 7, "query", "bm25", top_k=1
    )
    assert [item["chunk_id"] for item in result.results] == ["B1"]
    assert patched_retrieval["dense"] == []
    assert len(patched_retrieval["bm25"]) == 1
    assert patched_retrieval["rrf"] == []


def test_hybrid_experiment_uses_dense_bm25_and_rrf(patched_retrieval):
    result = adapters.run_retrieval_experiment(
        None, 7, "query", "hybrid", top_k=2
    )
    assert [item["chunk_id"] for item in result.results] == ["R1", "R2"]
    assert len(patched_retrieval["dense"]) == 1
    assert len(patched_retrieval["bm25"]) == 1
    assert len(patched_retrieval["rrf"]) == 1
    assert patched_retrieval["rerank"] == []


def test_hybrid_reranker_calls_reranker(patched_retrieval):
    result = adapters.run_retrieval_experiment(
        None, 7, "query", "hybrid_reranker", top_k=2
    )
    assert [item["chunk_id"] for item in result.results] == ["R1", "R2"]
    assert patched_retrieval["rerank"] == [("query", 2)]


def test_rewrite_experiment_uses_saved_rewritten_query(patched_retrieval):
    result = adapters.run_retrieval_experiment(
        None,
        7,
        "原始追问",
        "hybrid_reranker_rewrite",
        top_k=2,
        rewritten_query="包含上下文的完整查询",
    )
    assert result.query_used == "包含上下文的完整查询"
    assert result.rewrite_applied is True
    assert patched_retrieval["dense"][0][0] == "包含上下文的完整查询"
    assert patched_retrieval["bm25"][0][0] == "包含上下文的完整查询"
    assert patched_retrieval["rerank"] == [("包含上下文的完整查询", 2)]


def test_rewrite_experiment_falls_back_to_original_query(patched_retrieval):
    result = adapters.run_retrieval_experiment(
        None, 7, "原始追问", "hybrid_reranker_rewrite", top_k=2
    )
    assert result.query_used == "原始追问"
    assert result.rewrite_applied is False


def test_candidate_k_matches_online_candidate_policy():
    assert adapters.candidate_k_for(1) == 10
    assert adapters.candidate_k_for(5) == 15


@pytest.mark.parametrize("top_k", [0, -1, True, 1.2])
def test_invalid_top_k_rejected(top_k):
    with pytest.raises(ValueError):
        adapters.candidate_k_for(top_k)


def test_unknown_method_rejected():
    with pytest.raises(ValueError, match="未知实验方法"):
        adapters.run_retrieval_experiment(
            None, 7, "query", "unknown", top_k=5
        )
