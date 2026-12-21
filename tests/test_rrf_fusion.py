"""Independent tests for the production RRF fusion implementation."""

import math

import pytest

from backend.app.services.retrieval import (
    RRF_K,
    RetrievalError,
    _rrf_fusion,
)


def make_chunk(
    chunk_id,
    *,
    document_id=1,
    filename="sample.pdf",
    chunk_index=0,
    content=None,
    distance=0.2,
    similarity=0.8,
):
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "filename": filename,
        "chunk_index": chunk_index,
        "content": content or f"content for {chunk_id}",
        "distance": distance,
        "similarity": similarity,
    }


def test_rrf_k_baseline_is_60():
    assert RRF_K == 60


def test_same_chunk_hit_by_dense_and_bm25_is_fused_once_per_channel():
    dense = [
        make_chunk("shared", distance=0.12, similarity=0.88),
        make_chunk("dense-only"),
    ]
    bm25 = [
        make_chunk(
            "shared",
            filename="bm25-copy.pdf",
            content="BM25 duplicate content",
        ),
        make_chunk("bm25-only"),
    ]

    results = _rrf_fusion(dense, bm25, top_k=3)

    assert [item["chunk_id"] for item in results] == [
        "shared",
        "dense-only",
        "bm25-only",
    ]
    shared = results[0]
    assert shared["distance"] == pytest.approx(0.12)
    assert shared["similarity"] == pytest.approx(0.88)
    assert shared["filename"] == "sample.pdf"
    assert all("_rrf_score" not in item for item in results)


def test_completely_disjoint_channels_keep_stable_tie_order():
    dense = [make_chunk("dense-1"), make_chunk("dense-2")]
    bm25 = [make_chunk("bm25-1"), make_chunk("bm25-2")]

    results = _rrf_fusion(dense, bm25, top_k=4)

    assert [item["chunk_id"] for item in results] == [
        "dense-1",
        "bm25-1",
        "dense-2",
        "bm25-2",
    ]


def test_duplicate_chunk_in_one_channel_contributes_only_once():
    dense = [
        make_chunk("A"),
        make_chunk("A", filename="duplicate.pdf"),
        make_chunk("B"),
    ]
    bm25 = [make_chunk("B")]

    results = _rrf_fusion(dense, bm25, top_k=2)

    assert [item["chunk_id"] for item in results] == ["B", "A"]
    assert len({item["chunk_id"] for item in results}) == 2


def test_rrf_rank_calculation_orders_results_by_reciprocal_rank_sum():
    dense = [
        make_chunk("A"),
        make_chunk("B"),
        make_chunk("C"),
    ]
    bm25 = [
        make_chunk("B"),
        make_chunk("C"),
        make_chunk("A"),
    ]

    expected_scores = {
        "A": 1 / (RRF_K + 1) + 1 / (RRF_K + 3),
        "B": 1 / (RRF_K + 2) + 1 / (RRF_K + 1),
        "C": 1 / (RRF_K + 3) + 1 / (RRF_K + 2),
    }
    expected_order = sorted(
        expected_scores,
        key=expected_scores.get,
        reverse=True,
    )

    results = _rrf_fusion(dense, bm25, top_k=3)

    assert [item["chunk_id"] for item in results] == expected_order
    assert expected_order == ["B", "A", "C"]


def test_top_k_truncates_after_fusion():
    dense = [make_chunk(f"D{i}") for i in range(5)]
    bm25 = [make_chunk(f"B{i}") for i in range(5)]

    results = _rrf_fusion(dense, bm25, top_k=3)

    assert len(results) == 3
    assert [item["chunk_id"] for item in results] == [
        "D0",
        "B0",
        "D1",
    ]


@pytest.mark.parametrize(
    "bad_result",
    [
        {},
        {"chunk_id": ""},
        {"chunk_id": "   "},
        {"chunk_id": None},
    ],
)
def test_invalid_chunk_id_raises_retrieval_error(bad_result):
    with pytest.raises(RetrievalError, match="chunk_id"):
        _rrf_fusion([bad_result], [], top_k=5)


@pytest.mark.parametrize(
    "missing_field",
    ["document_id", "filename", "chunk_index", "content"],
)
def test_missing_required_chunk_field_raises_retrieval_error(missing_field):
    item = make_chunk("A")
    item.pop(missing_field)

    with pytest.raises(RetrievalError, match=missing_field):
        _rrf_fusion([], [item], top_k=5)


@pytest.mark.parametrize("missing_field", ["distance", "similarity"])
def test_dense_requires_distance_and_similarity(missing_field):
    item = make_chunk("A")
    item.pop(missing_field)

    with pytest.raises(RetrievalError, match="distance/similarity"):
        _rrf_fusion([item], [], top_k=5)


@pytest.mark.parametrize(
    "field,value",
    [
        ("distance", "not-a-number"),
        ("similarity", "not-a-number"),
        ("distance", math.inf),
        ("similarity", math.nan),
    ],
)
def test_dense_rejects_invalid_or_non_finite_scores(field, value):
    item = make_chunk("A")
    item[field] = value

    with pytest.raises(RetrievalError, match="distance/similarity|无效相似度"):
        _rrf_fusion([item], [], top_k=5)


def test_non_dictionary_result_raises_retrieval_error():
    with pytest.raises(RetrievalError, match="无效检索结果项"):
        _rrf_fusion([None], [], top_k=5)


def test_empty_inputs_return_empty_list():
    assert _rrf_fusion([], [], top_k=5) == []


def test_single_channel_results_are_supported():
    dense_only = _rrf_fusion([make_chunk("D1")], [], top_k=5)
    bm25_only = _rrf_fusion([], [make_chunk("B1")], top_k=5)

    assert [item["chunk_id"] for item in dense_only] == ["D1"]
    assert [item["chunk_id"] for item in bm25_only] == ["B1"]


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "5"])
def test_invalid_top_k_raises_retrieval_error(top_k):
    with pytest.raises(RetrievalError, match="top_k"):
        _rrf_fusion([], [], top_k=top_k)


def test_inputs_are_not_mutated():
    dense = [make_chunk("A")]
    bm25 = [make_chunk("B")]
    dense_before = [dict(item) for item in dense]
    bm25_before = [dict(item) for item in bm25]

    _rrf_fusion(dense, bm25, top_k=2)

    assert dense == dense_before
    assert bm25 == bm25_before
