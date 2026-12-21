
from types import SimpleNamespace

from backend.app.services import retrieval


class FakeEmbeddingClient:

    def embed_texts(self, texts):
        return [[0.1, 0.2, 0.3]]


class FakeVectorStore:

    def count(self):
        return 2

    def search(self, **kwargs):
        return [
            {
                "chunk_id": "101",
                "metadata": {
                    "document_id": 1,
                    "chunk_index": 0,
                },
                "content": "企业知识库使用向量检索",
                "distance": 0.1,
            },
            {
                "chunk_id": "102",
                "metadata": {
                    "document_id": 1,
                    "chunk_index": 1,
                },
                "content": "FastAPI 是 Python Web 框架",
                "distance": 0.2,
            },
        ]


class FakeDB:

    def scalars(self, statement):
        document = SimpleNamespace(
            id=1,
            user_id=7,
            original_filename="test.pdf",
        )

        return SimpleNamespace(
            all=lambda: [document]
        )


def test_hybrid_retrieval_pipeline(monkeypatch):

    monkeypatch.setattr(
        retrieval,
        "get_embedding_client",
        lambda: FakeEmbeddingClient(),
    )

    monkeypatch.setattr(
        retrieval,
        "get_vector_store",
        lambda: FakeVectorStore(),
    )

    monkeypatch.setattr(
        retrieval,
        "retrieve_bm25_chunks",
        lambda **kwargs: [
            {
                "chunk_id": "101",
                "document_id": 1,
                "filename": "test.pdf",
                "chunk_index": 0,
                "content": "企业知识库使用向量检索",
                "bm25_score": 1.5,
            },
            {
                "chunk_id": "103",
                "document_id": 1,
                "filename": "test.pdf",
                "chunk_index": 2,
                "content": "RAG 系统通过检索增强生成",
                "bm25_score": 1.2,
            },
        ],
    )

    rerank_called = {}

    def fake_rerank(query, chunks, top_k):

        rerank_called["query"] = query

        ids = [
            item["chunk_id"]
            for item in chunks
        ]

        assert ids == ["101", "102", "103"]

        return [
            {**chunks[2], "_rerank_score": 0.99},
            {**chunks[0], "_rerank_score": 0.95},
            {**chunks[1], "_rerank_score": 0.10},
        ][:top_k]

    monkeypatch.setattr(
        retrieval,
        "rerank_chunks",
        fake_rerank,
    )

    results = retrieval.retrieve_chunks(
        db=FakeDB(),
        user_id=7,
        query="企业知识库是什么",
        top_k=3,
    )

    assert len(results) == 3

    assert [
        item["chunk_id"]
        for item in results
    ] == ["103", "101", "102"]

    assert rerank_called["query"] == "企业知识库是什么"

    assert "_rerank_score" not in results[0]

    assert results[0]["filename"] == "test.pdf"
