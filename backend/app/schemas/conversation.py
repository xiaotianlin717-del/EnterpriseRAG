from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from backend.app.schemas.message import MessageResponse


class ConversationCreateRequest(BaseModel):
    """创建会话请求。"""

    title: str = Field(
        default="新建会话",
        min_length=1,
        max_length=200,
    )


class ConversationUpdateRequest(BaseModel):
    """更新会话请求。"""

    title: str = Field(
        min_length=1,
        max_length=200,
    )


class ConversationResponse(BaseModel):
    """会话基本信息。"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationDetailResponse(ConversationResponse):
    """会话详情，包含消息列表。"""

    messages: list[MessageResponse] = Field(default_factory=list)


class ConversationListResponse(BaseModel):
    """会话分页响应。"""

    items: list[ConversationResponse]
    total: int
