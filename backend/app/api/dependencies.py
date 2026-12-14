
from fastapi import Request

from backend.app.llm.client import LLMClient


def get_llm_client(request: Request) -> LLMClient:
    """获取应用生命周期内共享的 LLMClient"""

    return request.app.state.llm_client
