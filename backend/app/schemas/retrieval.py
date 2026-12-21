
from pydantic import BaseModel, Field


class RetrievalRequest(BaseModel):
    """向量检索请求"""

    query: str = Field(
        min_length=1,
        max_length=4000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    min_similarity: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
    )


class RetrievalSource(BaseModel):
    """检索来源"""

    chunk_id: str
    document_id: int
    filename: str
    chunk_index: int
    content: str
    distance: float
    similarity: float


class RetrievalResponse(BaseModel):
    """检索响应"""

    query: str
    count: int
    results: list[RetrievalSource]
