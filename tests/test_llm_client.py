
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from backend.app.llm.client import LLMClient, LLMClientError


def create_client():
    """创建测试客户端，不发送真实 API 请求"""

    return LLMClient(
        api_key="test-api-key",
        base_url="https://api.deepseek.com",
        model="deepseek-flash",
    )


def create_mock_response():
    """模拟大模型 API 响应"""

    return SimpleNamespace(
        model="deepseek-flash",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="RAG是一种检索增强生成技术。"
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        ),
    )


def test_client_initialization():
    """测试客户端初始化"""

    client = create_client()

    assert client.model == "deepseek-flash"

    asyncio.run(client.close())


def test_missing_api_key():
    """测试 API Key 缺失"""

    with pytest.raises(ValueError):
        LLMClient(
            api_key="",
            base_url="https://api.deepseek.com",
            model="deepseek-flash",
        )


def test_chat_success():
    """测试正常聊天调用"""

    async def run_test():
        client = create_client()
        mock_response = create_mock_response()

        with patch.object(
            client.client.chat.completions,
            "create",
            new_callable=AsyncMock,
        ) as mock_create:

            mock_create.return_value = mock_response

            response = await client.chat(
                messages=[
                    {
                        "role": "user",
                        "content": "什么是RAG？",
                    }
                ]
            )

            assert response.content == "RAG是一种检索增强生成技术。"
            assert response.model == "deepseek-flash"
            assert response.prompt_tokens == 10
            assert response.completion_tokens == 20
            assert response.total_tokens == 30

            mock_create.assert_awaited_once()

        await client.close()

    asyncio.run(run_test())


def test_empty_response():
    """测试模型返回空结果"""

    async def run_test():
        client = create_client()

        mock_response = SimpleNamespace(
            model="deepseek-flash",
            choices=[],
            usage=None,
        )

        with patch.object(
            client.client.chat.completions,
            "create",
            new_callable=AsyncMock,
        ) as mock_create:

            mock_create.return_value = mock_response

            with pytest.raises(LLMClientError):
                await client.chat(
                    messages=[
                        {
                            "role": "user",
                            "content": "测试",
                        }
                    ]
                )

        await client.close()

    asyncio.run(run_test())


def test_async_context_manager():
    """测试异步上下文管理器"""

    async def run_test():
        client = create_client()

        with patch.object(
            client.client,
            "close",
            new_callable=AsyncMock,
        ) as mock_close:

            async with client:
                pass

            mock_close.assert_awaited_once()

    asyncio.run(run_test())

