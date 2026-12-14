
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv
from openai import APIError, AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam


# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class LLMResponse:
    """统一的大模型响应结构"""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class LLMClientError(Exception):
    """大模型客户端异常"""

    pass


class LLMClient:
    """统一的大语言模型客户端"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 30.0,
        max_retries: int = 2,
    ):
        if not api_key:
            raise ValueError("LLM_API_KEY 未配置")

        if not base_url or not model:
            raise ValueError("LLM_BASE_URL 或 LLM_MODEL 未配置")

        self.model = model

        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    @classmethod
    def from_env(cls):
        """从项目根目录的 .env 加载配置"""

        load_dotenv(PROJECT_ROOT / ".env")

        return cls(
            api_key=os.getenv("LLM_API_KEY", ""),
            base_url=os.getenv("LLM_BASE_URL", ""),
            model=os.getenv("LLM_MODEL", ""),
        )

    async def chat(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        temperature: float = 0.2,
    ) -> LLMResponse:
        """发送聊天请求"""

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
            )

            if not response.choices:
                raise LLMClientError("模型返回结果为空")

            content = response.choices[0].message.content or ""

            usage = response.usage

            return LLMResponse(
                content=content,
                model=response.model,
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                total_tokens=usage.total_tokens if usage else 0,
            )

        except APIError as exc:
            raise LLMClientError(
                f"大模型 API 调用失败：{exc}"
            ) from exc

    async def close(self):
        """关闭 HTTP 客户端"""

        await self.client.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
