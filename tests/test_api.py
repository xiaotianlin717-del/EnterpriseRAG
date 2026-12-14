
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.api.dependencies import get_llm_client
from backend.app.llm.client import LLMResponse, LLMClientError


class FakeLLMClient:
    """模拟正常的大模型客户端"""

    async def chat(self, messages, temperature=0.2):
        return LLMResponse(
            content="RAG是一种检索增强生成技术。",
            model="deepseek-flash",
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        )


class FailingLLMClient:
    """模拟大模型服务异常"""

    async def chat(self, messages, temperature=0.2):
        raise LLMClientError("模拟模型服务异常")


@pytest.fixture
def client(monkeypatch):
    """创建测试客户端"""

    monkeypatch.setenv("LLM_API_KEY", "test-api-key")
    monkeypatch.setenv(
        "LLM_BASE_URL",
        "https://api.deepseek.com"
    )
    monkeypatch.setenv("LLM_MODEL", "deepseek-flash")

    app.dependency_overrides[get_llm_client] = (
        lambda: FakeLLMClient()
    )

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_health_api(client):
    """测试健康检查接口"""

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_api(client):
    """测试聊天接口"""

    response = client.post(
        "/api/v1/chat/completions",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "什么是RAG？"
                }
            ],
            "temperature": 0.2
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["content"] == "RAG是一种检索增强生成技术。"
    assert data["model"] == "deepseek-flash"
    assert data["usage"]["total_tokens"] == 30


def test_chat_validation(client):
    """测试请求参数校验"""

    response = client.post(
        "/api/v1/chat/completions",
        json={
            "messages": [],
            "temperature": 0.2
        }
    )

    assert response.status_code == 422


def test_llm_service_error(client):
    """测试大模型异常处理"""

    app.dependency_overrides[get_llm_client] = (
        lambda: FailingLLMClient()
    )

    response = client.post(
        "/api/v1/chat/completions",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "测试异常处理"
                }
            ],
            "temperature": 0.2
        }
    )

    assert response.status_code == 502

    data = response.json()

    assert data["error"]["code"] == "LLM_SERVICE_ERROR"
