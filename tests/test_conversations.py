import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.api.dependencies import (
    get_current_active_user,
    get_llm_client,
)
from backend.app.db.models import User
from backend.app.llm.client import LLMResponse


class FakeConversationLLM:
    """用于测试多轮 RAG 的模拟模型客户端。"""

    model = "test-model"

    def __init__(self):
        self.calls = []

    async def chat(self, messages, temperature=0.2):
        self.calls.append(messages)
        return LLMResponse(
            content="根据知识库资料，RAG 是检索增强生成技术。[来源 1]",
            model="test-model",
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        )


@pytest.fixture
def authenticated_client(client, db_session):
    user = User(
        username="conversation_test_user",
        email="conversation_test@example.com",
        hashed_password="test-hash",
        is_active=True,
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    app.dependency_overrides[get_current_active_user] = lambda: user

    yield client

    app.dependency_overrides.pop(get_current_active_user, None)
    app.dependency_overrides.pop(get_llm_client, None)


def test_conversation_crud(authenticated_client):
    response = authenticated_client.post(
        "/api/v1/conversations/",
        json={"title": "测试会话"},
    )

    assert response.status_code == 201
    conversation_id = response.json()["id"]
    assert response.json()["title"] == "测试会话"

    response = authenticated_client.get(
        "/api/v1/conversations/",
    )
    assert response.status_code == 200
    assert response.json()["total"] == 1

    response = authenticated_client.get(
        f"/api/v1/conversations/{conversation_id}",
    )
    assert response.status_code == 200
    assert response.json()["messages"] == []

    response = authenticated_client.patch(
        f"/api/v1/conversations/{conversation_id}",
        json={"title": "更新后的标题"},
    )
    assert response.status_code == 200
    assert response.json()["title"] == "更新后的标题"

    response = authenticated_client.delete(
        f"/api/v1/conversations/{conversation_id}",
    )
    assert response.status_code == 200

    response = authenticated_client.get(
        f"/api/v1/conversations/{conversation_id}",
    )
    assert response.status_code == 404


def test_rag_ask_persists_multi_turn_history(
    authenticated_client,
    monkeypatch,
):
    fake_llm = FakeConversationLLM()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm

    def fake_retrieve_chunks(
        db,
        user_id,
        query,
        top_k=5,
        min_similarity=0.0,
    ):
        return [
            {
                "chunk_id": "chunk-1",
                "document_id": 1,
                "filename": "rag-introduction.pdf",
                "chunk_index": 0,
                "content": "RAG 是检索增强生成技术。",
                "distance": 0.1,
                "similarity": 0.9,
            }
        ]

    monkeypatch.setattr(
        "backend.app.api.v1.chat.retrieve_chunks",
        fake_retrieve_chunks,
    )

    first_response = authenticated_client.post(
        "/api/v1/chat/ask",
        json={"question": "什么是 RAG？"},
    )

    assert first_response.status_code == 200
    first_data = first_response.json()
    conversation_id = first_data["conversation_id"]

    assert first_data["retrieval_count"] == 1
    assert conversation_id > 0

    second_response = authenticated_client.post(
        "/api/v1/chat/ask",
        json={
            "question": "它有什么作用？",
            "conversation_id": conversation_id,
        },
    )

    assert second_response.status_code == 200
    assert second_response.json()["conversation_id"] == conversation_id

    # 第二次请求应携带第一轮 user 和 assistant 消息。
    second_call_messages = fake_llm.calls[-1]
    roles = [message["role"] for message in second_call_messages]

    assert roles.count("user") >= 2
    assert roles.count("assistant") >= 1

    detail_response = authenticated_client.get(
        f"/api/v1/conversations/{conversation_id}",
    )

    assert detail_response.status_code == 200
    messages = detail_response.json()["messages"]

    assert len(messages) == 4
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert messages[2]["role"] == "user"
    assert messages[3]["role"] == "assistant"


def test_rag_ask_uses_rewritten_query_but_keeps_original_question(
    authenticated_client,
    monkeypatch,
):
    from types import SimpleNamespace

    fake_llm = FakeConversationLLM()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    retrieval_queries = []

    def fake_retrieve_chunks(db, user_id, query, top_k=5, min_similarity=0.0):
        retrieval_queries.append(query)
        return [{
            "chunk_id": "chunk-query-rewrite",
            "document_id": 1,
            "filename": "rag-introduction.pdf",
            "chunk_index": 0,
            "content": "RAG 是检索增强生成技术。",
            "distance": 0.1,
            "similarity": 0.9,
        }]

    async def fake_rewrite_query(llm, query, history):
        if query == "它有什么作用？":
            assert history
            assert "RAG" in history[-1]["content"]
            return SimpleNamespace(
                original_query=query,
                rewritten_query="RAG 技术有什么作用？",
                was_rewritten=True,
                reason="rewritten",
                elapsed_ms=0.5,
            )
        return SimpleNamespace(
            original_query=query,
            rewritten_query=query,
            was_rewritten=False,
            reason="no_history",
            elapsed_ms=0.0,
        )

    monkeypatch.setattr(
        "backend.app.api.v1.chat.retrieve_chunks", fake_retrieve_chunks
    )
    monkeypatch.setattr(
        "backend.app.api.v1.chat.rewrite_query", fake_rewrite_query
    )

    first_response = authenticated_client.post(
        "/api/v1/chat/ask",
        json={"question": "什么是 RAG？"},
    )
    assert first_response.status_code == 200
    conversation_id = first_response.json()["conversation_id"]

    original_question = "它有什么作用？"
    second_response = authenticated_client.post(
        "/api/v1/chat/ask",
        json={
            "question": original_question,
            "conversation_id": conversation_id,
        },
    )
    assert second_response.status_code == 200
    second_data = second_response.json()

    assert retrieval_queries == ["什么是 RAG？", "RAG 技术有什么作用？"]
    assert second_data["question"] == original_question
    assert second_data["conversation_id"] == conversation_id

    second_call_messages = fake_llm.calls[1]
    assert original_question in second_call_messages[-1]["content"]

    detail_response = authenticated_client.get(
        f"/api/v1/conversations/{conversation_id}",
    )
    assert detail_response.status_code == 200
    saved_messages = detail_response.json()["messages"]
    assert saved_messages[2]["role"] == "user"
    assert saved_messages[2]["content"] == original_question


def test_conversation_access_is_user_scoped(authenticated_client, db_session):
    response = authenticated_client.post(
        "/api/v1/conversations/",
        json={"title": "用户 A 的会话"},
    )
    conversation_id = response.json()["id"]

    another_user = User(
        username="conversation_other_user",
        email="conversation_other@example.com",
        hashed_password="test-hash",
        is_active=True,
    )
    db_session.add(another_user)
    db_session.commit()
    db_session.refresh(another_user)

    app.dependency_overrides[get_current_active_user] = lambda: another_user

    response = authenticated_client.get(
        f"/api/v1/conversations/{conversation_id}",
    )

    assert response.status_code == 404
