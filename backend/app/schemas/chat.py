
from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """聊天消息"""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    """聊天请求"""

    messages: list[ChatMessage] = Field(min_length=1)

    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
    )


class TokenUsage(BaseModel):
    """Token 使用情况"""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponse(BaseModel):
    """聊天响应"""

    content: str
    model: str
    usage: TokenUsage
