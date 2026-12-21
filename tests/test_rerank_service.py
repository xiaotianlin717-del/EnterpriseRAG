
import pytest

from backend.app.services import rerank_service
from backend.app.reranker.client import RerankerClientError


class FakeReranker:
    """模拟 Reranker 模型"""

    def compute_scores(self, query, documents):
        return [0.2, 0.95, 0.5]


def test_rerank_chunks_sort_and_top_k(monkeypatch):

    monkeypatch.setattr(
        rerank_service,
        "get_reranker_client",
        lambda: FakeReranker(),
    )

    chunks = [
        {"chunk_id": "1", "content": "MySQL 数据库"},
        {"chunk_id": "2", "content": "企业知识库问答系统"},
        {"chunk_id": "3", "content": "Python 编程"},
    ]

    results = rerank_service.rerank_chunks(
        query="企业知识库是什么",
        chunks=chunks,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "2"
    assert results[1]["chunk_id"] == "3"

    assert results[0]["_rerank_score"] == 0.95


def test_rerank_empty_chunks():

    results = rerank_service.rerank_chunks(
        query="企业知识库",
        chunks=[],
    )

    assert results == []


def test_rerank_empty_query():

    with pytest.raises(ValueError):
        rerank_service.rerank_chunks(
            query=" ",
            chunks=[{"content": "测试文本"}],
        )


def test_rerank_invalid_top_k():

    with pytest.raises(ValueError):
        rerank_service.rerank_chunks(
            query="测试问题",
            chunks=[{"content": "测试文本"}],
            top_k=0,
        )


def test_rerank_client_error(monkeypatch):

    class BrokenReranker:
        def compute_scores(self, query, documents):
            raise RerankerClientError("测试异常")

    monkeypatch.setattr(
        rerank_service,
        "get_reranker_client",
        lambda: BrokenReranker(),
    )

    with pytest.raises(rerank_service.RerankServiceError):
        rerank_service.rerank_chunks(
            query="测试问题",
            chunks=[{"content": "测试文本"}],
        )
