from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """聊天消息。"""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    """普通聊天请求。"""

    messages: list[ChatMessage] = Field(min_length=1)

    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
    )


class TokenUsage(BaseModel):
    """Token 使用情况。"""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponse(BaseModel):
    """普通聊天响应。"""

    content: str
    model: str
    usage: TokenUsage


class RAGAskRequest(BaseModel):
    """RAG 问答请求，支持多轮会话。"""

    question: str = Field(
        min_length=1,
        max_length=4000,
    )

    conversation_id: int | None = Field(
        default=None,
        ge=1,
        description="已有会话 ID；为空时自动创建新会话",
    )

    history_turns: int = Field(
        default=10,
        ge=0,
        le=50,
        description="携带最近多少轮历史对话",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    min_similarity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
    )


class RAGSource(BaseModel):
    """RAG 引用来源。"""

    source_index: int
    chunk_id: str
    document_id: int
    filename: str
    chunk_index: int
    content: str
    distance: float
    similarity: float


class RAGAskResponse(BaseModel):
    """RAG 问答响应。"""

    conversation_id: int
    question: str
    answer: str
    model: str
    retrieval_count: int
    sources: list[RAGSource]
    usage: TokenUsage
