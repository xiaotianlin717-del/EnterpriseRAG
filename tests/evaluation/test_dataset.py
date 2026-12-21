"""Tests for the Golden Dataset schema and JSONL loader."""

import json

import pytest
from pydantic import ValidationError

from backend.evaluation.dataset import (
    DatasetValidationError,
    assert_benchmark_ready,
    load_dataset,
    summarize_dataset,
)
from backend.evaluation.schemas import GoldenQuery


def make_record(**overrides):
    payload = {
        "query_id": "q001",
        "query": "企业知识库如何实现混合检索？",
        "query_type": "technical",
        "relevant_chunks": {"101": 3, "102": 2},
    }
    payload.update(overrides)
    return payload


def write_jsonl(path, records):
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in records),
        encoding="utf-8",
    )
    return path


def test_valid_record():
    record = GoldenQuery.model_validate(make_record())
    assert record.query_id == "q001"
    assert record.relevant_chunks == {"101": 3, "102": 2}


@pytest.mark.parametrize("grade", [-1, 4, 1.5, True, "3"])
def test_invalid_relevance_grade(grade):
    with pytest.raises(ValidationError):
        GoldenQuery.model_validate(
            make_record(relevant_chunks={"101": grade})
        )


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        GoldenQuery.model_validate(make_record(unexpected="value"))


def test_multi_turn_requires_history():
    with pytest.raises(ValidationError, match="history"):
        GoldenQuery.model_validate(make_record(query_type="multi_turn"))


def test_multi_turn_with_history_is_valid():
    record = GoldenQuery.model_validate(
        make_record(
            query_type="multi_turn",
            history=[
                {"role": "user", "content": "介绍一下系统检索架构"},
                {"role": "assistant", "content": "系统使用 Dense 与 BM25"},
            ],
            rewritten_query="EnterpriseRAG 使用了哪些混合检索方法？",
        )
    )
    assert len(record.history) == 2
    assert record.rewritten_query


def test_cross_document_requires_two_source_documents():
    with pytest.raises(ValidationError, match="两个"):
        GoldenQuery.model_validate(
            make_record(
                query_type="cross_document",
                source_document_ids=["doc-1"],
            )
        )


def test_no_answer_cannot_have_positive_relevance():
    with pytest.raises(ValidationError, match="正相关"):
        GoldenQuery.model_validate(
            make_record(
                query_type="no_answer",
                relevant_chunks={"101": 1},
                answerable=False,
            )
        )


def test_human_verified_requires_provenance():
    with pytest.raises(ValidationError, match="annotator"):
        GoldenQuery.model_validate(
            make_record(annotation_status="human_verified")
        )


def test_jsonl_load_and_summary(tmp_path):
    path = write_jsonl(
        tmp_path / "golden.jsonl",
        [
            make_record(),
            make_record(
                query_id="q002",
                query="BM25 的作用是什么？",
                query_type="keyword",
                relevant_chunks={"103": 2},
                answerable=True,
            ),
        ],
    )

    records = load_dataset(path)
    summary = summarize_dataset(records)

    assert len(records) == 2
    assert summary["total_queries"] == 2
    assert summary["query_type_counts"]["technical"] == 1
    assert summary["query_type_counts"]["keyword"] == 1
    assert summary["answerable_queries"] == 1


def test_duplicate_query_id_is_rejected(tmp_path):
    path = write_jsonl(
        tmp_path / "duplicate.jsonl",
        [make_record(), make_record()],
    )

    with pytest.raises(DatasetValidationError, match="重复"):
        load_dataset(path)


def test_invalid_json_reports_line_number(tmp_path):
    path = tmp_path / "broken.jsonl"
    first_line = json.dumps(make_record(), ensure_ascii=False)
    path.write_text(first_line + chr(10) + "{broken json", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="第 2 行"):
        load_dataset(path)


def test_require_human_verified_rejects_draft(tmp_path):
    path = write_jsonl(tmp_path / "draft.jsonl", [make_record()])

    with pytest.raises(DatasetValidationError, match="人工标注"):
        load_dataset(path, require_human_verified=True)


def test_benchmark_ready_requires_30_and_type_coverage(tmp_path):
    path = write_jsonl(tmp_path / "small.jsonl", [make_record()])

    with pytest.raises(DatasetValidationError, match="至少 30 条"):
        assert_benchmark_ready(path, min_queries=30)
