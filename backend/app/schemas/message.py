from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class MessageResponse(BaseModel):
    """聊天消息响应。"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    conversation_id: int
    role: str
    content: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    model: str | None = None
    token_usage: dict[str, Any] | None = None
    created_at: datetime


class MessageListResponse(BaseModel):
    """消息分页响应。"""

    items: list[MessageResponse]
    total: int
