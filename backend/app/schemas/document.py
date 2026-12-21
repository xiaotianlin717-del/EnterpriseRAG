
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    """文档信息响应模型"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    original_filename: str
    file_extension: str
    content_type: str | None
    file_size: int
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """文档列表响应模型"""

    items: list[DocumentResponse]
    total: int
