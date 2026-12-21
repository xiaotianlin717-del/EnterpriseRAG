
from types import SimpleNamespace

import pytest

from backend.app.services.bm25_retrieval import (
    retrieve_bm25_chunks,
    tokenize_text,
)


class FakeResult:

    def __init__(self, rows):
        self.rows = rows

    def all(self):
        return self.rows


class FakeSession:

    def __init__(self, rows):
        self.rows = rows

    def execute(self, statement):
        return FakeResult(self.rows)


def create_row(
    chunk_id,
    content,
    filename="test.txt",
):
    chunk = SimpleNamespace(
        id=chunk_id,
        document_id=1,
        chunk_index=chunk_id - 1,
        content=content,
    )

    document = SimpleNamespace(
        id=1,
        user_id=1,
        original_filename=filename,
    )

    return chunk, document


def test_tokenize_chinese():

    tokens = tokenize_text(
        "企业知识库使用 FastAPI"
    )

    assert "fastapi" in tokens
    assert len(tokens) > 1



def test_bm25_retrieve():

    rows = [
        create_row(
            1,
            "FastAPI 是一个 Python Web 开发框架",
        ),
        create_row(
            2,
            "MySQL 是一个关系型数据库",
        ),
        create_row(
            3,
            "Redis 是一个高性能缓存数据库",
        ),
    ]

    db = FakeSession(rows)

    results = retrieve_bm25_chunks(
        db=db,
        user_id=1,
        query="FastAPI",
        top_k=3,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "1"
    assert results[0]["bm25_score"] > 0


    db = FakeSession(rows)

    results = retrieve_bm25_chunks(
        db=db,
        user_id=1,
        query="FastAPI",
        top_k=2,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "1"
    assert results[0]["bm25_score"] > 0


def test_bm25_empty_query():

    db = FakeSession([])

    with pytest.raises(ValueError):

        retrieve_bm25_chunks(
            db=db,
            user_id=1,
            query="",
        )


def test_bm25_no_match():

    rows = [
        create_row(
            1,
            "FastAPI 是一个 Python Web 开发框架",
        ),
        create_row(
            2,
            "MySQL 是一个关系型数据库",
        ),
    ]

    db = FakeSession(rows)

    results = retrieve_bm25_chunks(
        db=db,
        user_id=1,
        query="Redis",
    )

    assert results == []
